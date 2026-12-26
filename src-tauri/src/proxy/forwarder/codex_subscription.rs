//! Codex subscription requests use the client's native Responses protocol.
//! Leave the wire representation alone except for the resolved model, foreign
//! history and explicit privacy safeguards.

use super::*;
use crate::proxy::{body_filter, codex_quota_protection, providers::codex_compaction};
use http::HeaderMap;
use serde_json::value::RawValue;

#[derive(Clone)]
pub(crate) struct CodexRequestEncoding(pub String);

impl RequestForwarder {
    pub(super) fn subscription_body(
        &self,
        body: &mut Value,
        original: Option<&[u8]>,
    ) -> Result<Vec<u8>, ProxyError> {
        let scrubbed = codex_compaction::scrub_ccswitch_state_for_official(body);
        let redacted = self.apply_privacy_filter(&AppType::Codex, body, "subscription");
        let stripped = body_filter::strip_private_params(body, &[]);
        // Rectifier retries have no original bytes. Never replay unfiltered text.
        match original.filter(|_| !redacted && !stripped) {
            Some(raw) => patch_subscription_json(raw, body, scrubbed),
            None => serde_json::to_vec(body).map_err(|e| ProxyError::Internal(e.to_string())),
        }
    }

    pub(super) async fn forward_subscription(
        &self,
        attempt: &Attempt<'_>,
        mut body: Value,
        original: Option<&[u8]>,
        base_url: &str,
        token: &str,
    ) -> Result<(ProxyResponse, Option<String>, Option<String>), ProxyError> {
        let url = attempt.adapter.build_url(base_url, attempt.endpoint);
        let (address, port) = {
            let status = self.status.read().await;
            (status.address.clone(), status.port)
        };
        crate::proxy::upstream_guard::reject_self_forwarding(&url, &address, port).await?;
        let model = body["model"]
            .as_str()
            .ok_or_else(|| ProxyError::InvalidRequest("Missing subscription model".into()))?
            .to_owned();
        self.set_last_outbound_model(Some(model.clone()));

        let bytes = self.subscription_body(&mut body, original)?;
        let mut headers = subscription_headers(attempt.headers);
        let bytes = if let Some(encoding) = attempt.extensions.get::<CodexRequestEncoding>() {
            let value = http::HeaderValue::from_str(&encoding.0)
                .map_err(|_| ProxyError::InvalidRequest("Invalid Content-Encoding".into()))?;
            headers.insert(http::header::CONTENT_ENCODING, value);
            let coding = encoding.0.clone();
            tokio::task::spawn_blocking(move || encode_subscription_body(bytes, &coding))
                .await
                .map_err(|e| ProxyError::Internal(e.to_string()))?
                .map_err(|e| ProxyError::Internal(format!("Failed to encode Codex request: {e}")))?
        } else {
            bytes
        };
        reject_proxy_placeholder_for_managed_account_upstream(&url, &headers)?;
        let streaming = is_streaming_request(attempt.endpoint, &body, &headers);
        let target = crate::redact_url_origin_for_log(&url);
        log::info!("[Codex] >>> 请求目标: {target} (model={model})");
        let response = self
            .send_once(
                &url,
                &target,
                attempt.method,
                headers,
                attempt.extensions,
                bytes,
                streaming,
                false,
                None,
            )
            .await?;
        codex_quota_protection::observe_response(
            token,
            attempt.headers,
            Some(&model),
            response.headers(),
        );
        if response.status() == http::StatusCode::FORBIDDEN {
            return Err(codex_official_forbidden(response, None).await?);
        }
        if !response.status().is_success() {
            return Err(upstream_error(response, None).await?);
        }
        // Never interpret compressed bytes as plaintext SSE.
        let inspect = streaming
            && self.rectifier_config.enabled
            && get_content_encoding(response.headers()).is_none()
            && carries_opaque_state(&body);
        let response = self
            .validate_success_response(
                response,
                streaming,
                false,
                None,
                inspect.then_some(&body),
                None,
            )
            .await?;
        Ok((response, None, Some(model)))
    }
}

fn subscription_headers(incoming: &HeaderMap) -> HeaderMap {
    let mut headers = incoming.clone();
    crate::proxy::response_processor::strip_hop_by_hop_response_headers(&mut headers);
    // The HTTP client supplies the new authority, framing and content coding.
    // Credentials for other providers must never accompany a ChatGPT login.
    for key in [
        "host",
        "content-length",
        "content-encoding",
        "content-md5",
        "digest",
        "content-digest",
        "x-api-key",
        "x-goog-api-key",
        "proxy-authorization",
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-real-ip",
        "cf-connecting-ip",
        "cf-ipcountry",
        "cf-ray",
        "cf-visitor",
        "true-client-ip",
    ] {
        headers.remove(key);
    }
    headers
}

/// The model alias changes the payload, so reapply the client's codings in
/// their original order, regardless of size or compression ratio.
fn encode_subscription_body(mut bytes: Vec<u8>, coding: &str) -> std::io::Result<Vec<u8>> {
    use flate2::{
        write::{GzEncoder, ZlibEncoder},
        Compression,
    };
    use std::io::Write;

    for encoding in coding.split(',').map(str::trim) {
        bytes = match encoding {
            "" | "identity" => continue,
            "zstd" | "zst" => zstd::stream::encode_all(bytes.as_slice(), 3)?,
            "gzip" | "x-gzip" => {
                let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
                encoder.write_all(&bytes)?;
                encoder.finish()?
            }
            "deflate" => {
                let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
                encoder.write_all(&bytes)?;
                encoder.finish()?
            }
            "br" => {
                let mut out = Vec::new();
                let params = brotli::enc::BrotliEncoderParams {
                    quality: 4,
                    ..Default::default()
                };
                brotli::BrotliCompress(&mut bytes.as_slice(), &mut out, &params)?;
                out
            }
            _ => return Err(std::io::Error::other("Unsupported content encoding")),
        };
    }
    Ok(bytes)
}

/// RawValue borrows exact value slices from `raw`, even for escaped keys and
/// nested objects. Duplicate routing fields are rejected by the derived visitor.
fn patch_subscription_json(
    raw: &[u8],
    body: &Value,
    scrubbed: bool,
) -> Result<Vec<u8>, ProxyError> {
    #[derive(serde::Deserialize)]
    struct Fields<'a> {
        #[serde(borrow)]
        model: &'a RawValue,
        #[serde(borrow)]
        input: Option<&'a RawValue>,
    }
    let fields: Fields<'_> = serde_json::from_slice(raw)
        .map_err(|e| ProxyError::InvalidRequest(format!("Invalid Codex request: {e}")))?;
    let mut edits = vec![(fields.model.get(), &body["model"])];
    if scrubbed {
        let input = fields
            .input
            .ok_or_else(|| ProxyError::InvalidRequest("Missing input".into()))?;
        edits.push((input.get(), &body["input"]));
    }
    edits.sort_unstable_by_key(|(slice, _)| slice.as_ptr());
    let mut output = Vec::with_capacity(raw.len());
    let mut copied = 0;
    for (slice, replacement) in edits {
        let start = slice.as_ptr() as usize - raw.as_ptr() as usize;
        output.extend_from_slice(&raw[copied..start]);
        serde_json::to_writer(&mut output, replacement)
            .map_err(|e| ProxyError::Internal(e.to_string()))?;
        copied = start + slice.len();
    }
    output.extend_from_slice(&raw[copied..]);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_content_codings_round_trip() {
        let raw = br#"{ "model": "gpt", "input": "hello" }"#;
        for coding in [
            "gzip",
            "x-gzip",
            "deflate",
            "br",
            "zstd",
            "zst",
            "gzip, zstd",
        ] {
            let encoded = encode_subscription_body(raw.to_vec(), coding).unwrap();
            let decoded = decompress_body_with_limit(coding, &encoded, 4096)
                .unwrap()
                .unwrap();
            assert_eq!(decoded, raw, "{coding}");
        }
    }

    #[test]
    fn duplicate_routing_fields_are_never_forwarded() {
        for raw in [
            r#"{"model":"a","mo\u0064el":"b"}"#,
            r#"{"input":"old","model":"a","input":"new"}"#,
        ] {
            let body = serde_json::from_str(raw).unwrap();
            assert!(matches!(
                patch_subscription_json(raw.as_bytes(), &body, false),
                Err(ProxyError::InvalidRequest(_))
            ));
        }
    }
}
