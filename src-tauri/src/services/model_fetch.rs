//! 模型列表获取服务
//!
//! 通过 OpenAI 兼容的 GET /v1/models 端点获取供应商可用模型列表。
//! 主要面向第三方聚合站（硅基流动、OpenRouter 等），以及把 Anthropic
//! 协议挂在兼容子路径上的官方供应商（DeepSeek、Kimi、智谱 GLM 等）。

use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION, USER_AGENT};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::time::Duration;
use url::Url;

/// 获取到的模型信息
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FetchedModel {
    pub id: String,
    pub owned_by: Option<String>,
}

/// 模型列表响应的兼容格式。
///
/// OpenAI 兼容接口和 Anthropic 接口使用 `data` 字段；Codex 远端模型目录
/// （`{base}/models`，智谱 /api/v1 即此格式）使用 `models[].slug`。
///
/// `models` 收成 `Value` 而非强类型：部分供应商会在 `data` 旁附带任意形状的
/// `models`，而 serde 反序列化的是整个结构体，强类型字段一旦对不上就会连带
/// `data` 一起解析失败（#7593）。
#[derive(Debug, Deserialize)]
struct ModelsResponse {
    data: Option<Vec<ModelEntry>>,
    models: Option<serde_json::Value>,
    #[serde(flatten)]
    pagination: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
    owned_by: Option<String>,
    /// new-api 系中转站给每个模型标的接口类型，主类型排第一位，如
    /// `["image-generation", "gemini", "openai"]`。收成 `Value`：形状对不上时
    /// 只当没有这个字段，不连累整个响应解析失败（同 #7593）。
    #[serde(default)]
    supported_endpoint_types: Option<serde_json::Value>,
}

/// new-api 的非对话接口类型：图片、视频、向量、重排。
const NON_CHAT_ENDPOINT_TYPES: &[&str] = &[
    "image-generation",
    "openai-video",
    "embeddings",
    "jina-rerank",
];

/// 主接口类型（第一位）是图片 / 视频 / 向量 / 重排的模型选进编程客户端只会
/// 每条消息都失败（#10026），获取模型列表时直接滤掉。没有这个字段、形状不对、
/// 或主类型不认识的一律保留，不改变其他供应商的行为。
fn is_non_chat_model(entry: &ModelEntry) -> bool {
    let Some(serde_json::Value::Array(types)) = &entry.supported_endpoint_types else {
        return false;
    };
    types
        .first()
        .and_then(|t| t.as_str())
        .is_some_and(|t| NON_CHAT_ENDPOINT_TYPES.contains(&t))
}

/// `data[]` 转成选择器条目；`include_non_chat_models` 为 false 时滤掉非对话模型。
fn data_models(data: Vec<ModelEntry>, include_non_chat_models: bool) -> Vec<FetchedModel> {
    data.into_iter()
        .filter(|m| include_non_chat_models || !is_non_chat_model(m))
        .map(|m| FetchedModel {
            id: m.id,
            owned_by: m.owned_by,
        })
        .collect()
}

/// `models[]` 条目对应的模型 id：`slug` 优先，回退 OpenAI 风格的 `id`；
/// 非数组、非对象、非字符串或空串一律跳过，绝不报错。
///
/// 两者都没有时看 `name`：Google 写成 `models/<id>`，去掉前缀即可。New API 的
/// `/v1beta/models` 直接写 `<id>`、不带前缀，只有按 Gemini 协议取列表时
/// （`gemini_protocol`）才认，其他目录里的 `name` 可能只是显示名。
fn catalog_model_ids(models: Option<serde_json::Value>, gemini_protocol: bool) -> Vec<String> {
    let Some(serde_json::Value::Array(entries)) = models else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|m| {
            ["slug", "id"]
                .iter()
                .find_map(|k| m.get(k)?.as_str().filter(|s| !s.is_empty()))
                .or_else(|| {
                    let name = m.get("name")?.as_str()?;
                    name.strip_prefix("models/")
                        .or(gemini_protocol.then_some(name))
                        .filter(|s| !s.is_empty())
                })
        })
        .map(str::to_string)
        .collect()
}

/// 解析成功的响应转成选择器条目（按 id 排序）；有 `data` 用 `data`，否则看 `models`。
fn models_from_response(
    resp: ModelsResponse,
    api_format: Option<&str>,
    include_non_chat_models: bool,
) -> Vec<FetchedModel> {
    let mut models: Vec<FetchedModel> = if let Some(data) = resp.data {
        data_models(data, include_non_chat_models)
    } else {
        catalog_model_ids(resp.models, api_format == Some("google-generative-ai"))
            .into_iter()
            .map(|id| FetchedModel { id, owned_by: None })
            .collect()
    };
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models
}

const FETCH_TIMEOUT_SECS: u64 = 15;
const MAX_MODEL_PAGES: usize = 256;
const MAX_REQUEST_HEADERS: usize = 64;
const MAX_HEADER_NAME_BYTES: usize = 256;
const MAX_HEADER_VALUE_BYTES: usize = 16 * 1024;

/// 404/405 响应体截断长度：避免把几十 KB HTML 404 页整页保留到错误串里。
const ERROR_BODY_MAX_CHARS: usize = 512;

/// 已知的「Anthropic 协议兼容子路径」后缀；按长度降序，最长前缀优先匹配。
/// baseURL 命中这些后缀时，候选列表会追加「剥离后缀再拼 /v1/models / /models」的版本。
const KNOWN_COMPAT_SUFFIXES: &[&str] = &[
    "/api/claudecode",
    "/api/anthropic",
    "/apps/anthropic",
    "/api/coding",
    "/claudecode",
    "/anthropic",
    "/step_plan",
    "/coding",
    "/claude",
];

/// 获取供应商的可用模型列表
///
/// 使用 OpenAI 兼容的 GET /v1/models 端点，按候选列表顺序尝试。
/// `include_non_chat_models` 为 true 时不滤图片 / 视频 / 向量模型（WorkBuddy 能用
/// 第三方生图模型，#10129）。
#[allow(clippy::too_many_arguments)]
pub async fn fetch_models(
    base_url: &str,
    api_key: &str,
    is_full_url: bool,
    models_url_override: Option<&str>,
    user_agent: Option<HeaderValue>,
    api_format: Option<&str>,
    request_headers: Option<&BTreeMap<String, String>>,
    include_non_chat_models: bool,
) -> Result<Vec<FetchedModel>, String> {
    let candidates = if api_format == Some("google-generative-ai")
        && models_url_override.is_none()
        && !is_full_url
    {
        let base = base_url.trim_end_matches('/');
        let base = base
            .strip_suffix("/v1beta")
            .or_else(|| base.strip_suffix("/v1"))
            .unwrap_or(base);
        // 默认每页只回 50 个（Gemini / Gemma / Imagen / Veo 加起来早已超出），
        // 先要最大页，仍有 nextPageToken 时接着取。
        vec![format!("{base}/v1beta/models?pageSize=1000")]
    } else {
        build_models_url_candidates(base_url, is_full_url, models_url_override)?
    };
    let headers =
        build_model_fetch_headers(api_key, api_format, user_agent.as_ref(), request_headers)?;
    let mut last_err: Option<String> = None;
    let mut known_secrets = vec![api_key.to_string()];
    if let Some(request_headers) = request_headers {
        known_secrets.extend(request_headers.values().cloned());
    }

    for url in &candidates {
        log::debug!(
            "[ModelFetch] Trying endpoint: {}",
            crate::url_for_log_with_secrets(url, &known_secrets)
        );
        let response =
            get_page(&crate::proxy::http_client::get_for_url(url), url, &headers).await?;

        let status = response.status();

        if status.is_success() {
            return collect_pages(
                url,
                response,
                &headers,
                api_format,
                include_non_chat_models,
                &known_secrets,
            )
            .await;
        }

        if status == StatusCode::NOT_FOUND || status == StatusCode::METHOD_NOT_ALLOWED {
            let body = redact_model_fetch_error_body(
                response.text().await.unwrap_or_default(),
                &known_secrets,
            );
            last_err = Some(format!("HTTP {status}: {body}"));
            continue;
        }

        let body = redact_model_fetch_error_body(
            response.text().await.unwrap_or_default(),
            &known_secrets,
        );
        return Err(format!("HTTP {status}: {body}"));
    }

    Err(format!(
        "All candidates failed: {}",
        last_err.unwrap_or_else(|| "no candidates".to_string())
    ))
}

async fn get_page(
    client: &reqwest::Client,
    url: &str,
    headers: &HeaderMap,
) -> Result<reqwest::Response, String> {
    client
        .get(url)
        .headers(headers.clone())
        .timeout(Duration::from_secs(FETCH_TIMEOUT_SECS))
        .send()
        .await
        .map_err(|e| format!("Request failed: {}", e.without_url()))
}

// Only change pagination parameters on the original endpoint. A response must
// never be able to redirect the provider's API key or custom headers elsewhere.
fn with_params(url: &Url, params: &[(&str, &str)]) -> Url {
    let mut next = url.clone();
    next.query_pairs_mut()
        .clear()
        .extend_pairs(
            url.query_pairs()
                .filter(|(name, _)| !params.iter().any(|(key, _)| name == *key)),
        )
        .extend_pairs(params);
    next
}

fn next_link(headers: &HeaderMap) -> Option<String> {
    headers
        .get_all(reqwest::header::LINK)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|line| line.split(','))
        .find_map(|link| {
            let (href, rel) = link.trim().strip_prefix('<')?.split_once('>')?;
            rel.split(';')
                .any(|param| matches!(param.trim(), "rel=\"next\"" | "rel=next"))
                .then(|| href.to_string())
        })
}

fn linked_page(endpoint: &Url, link: &str) -> Result<Url, String> {
    let next = endpoint
        .join(link)
        .map_err(|_| "Invalid model list pagination link")?;
    if next.origin() != endpoint.origin()
        || next.path() != endpoint.path()
        || next.username() != endpoint.username()
        || next.password() != endpoint.password()
    {
        return Err("Model list pagination must stay on the original endpoint".into());
    }
    let pairs: Vec<_> = next.query_pairs().collect();
    let params: Vec<_> = pairs
        .iter()
        .map(|(key, value)| (key.as_ref(), value.as_ref()))
        .collect();
    Ok(with_params(endpoint, &params))
}

impl ModelsResponse {
    fn page_len(&self) -> usize {
        self.data.as_ref().map_or_else(
            || {
                self.models
                    .as_ref()
                    .and_then(|m| m.as_array())
                    .map_or(0, Vec::len)
            },
            Vec::len,
        )
    }

    fn field(&self, name: &str) -> Option<&serde_json::Value> {
        self.pagination
            .get(name)
            .or_else(|| self.pagination.get("pagination")?.get(name))
    }

    fn number(&self, name: &str) -> Option<u64> {
        let value = self.field(name)?;
        value.as_u64().or_else(|| value.as_str()?.parse().ok())
    }

    fn next_url(&self, url: &Url, api_format: Option<&str>, offset: u64) -> Option<Url> {
        let has_more = self.has_more();
        for (field, key) in [
            ("nextPageToken", "pageToken"),
            ("next_page_token", "page_token"),
            ("next_cursor", "cursor"),
            ("nextCursor", "cursor"),
        ] {
            if let Some(token) = self
                .field(field)
                .and_then(|v| v.as_str())
                .filter(|v| !v.is_empty())
            {
                return Some(with_params(url, &[(key, token)]));
            }
        }
        if let Some(page) = self
            .number("next_page")
            .or_else(|| self.number("nextPage"))
            .filter(|p| *p > 0)
        {
            return Some(with_params(url, &[("page", &page.to_string())]));
        }
        if let Some(next) = self.number("next_offset") {
            return Some(with_params(url, &[("offset", &next.to_string())]));
        }
        let total = self.number("total").or_else(|| self.number("total_count"));
        let current_page = self.number("page").or_else(|| self.number("current_page"));
        let more_pages = current_page
            .zip(self.number("total_pages"))
            .is_some_and(|(p, n)| p < n);
        if has_more != Some(true) && total.is_none_or(|n| offset >= n) && !more_pages {
            return None;
        }
        if let Some(page) = current_page {
            return Some(with_params(
                url,
                &[("page", &page.checked_add(1)?.to_string())],
            ));
        }
        if self.field("offset").is_some() || (total.is_some() && self.field("last_id").is_none()) {
            return Some(with_params(url, &[("offset", &offset.to_string())]));
        }
        // Use the last *raw* entry, before filtering non-chat models or sorting.
        let last = self
            .field("last_id")
            .and_then(|v| v.as_str())
            .or_else(|| self.data.as_ref()?.last().map(|entry| entry.id.as_str()))?;
        let key = if api_format == Some("anthropic-messages")
            || (self.field("first_id").is_some()
                && self.field("last_id").is_some()
                && self.field("object").is_none())
        {
            "after_id"
        } else {
            "after"
        };
        Some(with_params(url, &[(key, last)]))
    }

    fn has_more(&self) -> Option<bool> {
        self.field("has_more")
            .or_else(|| self.field("hasMore"))
            .and_then(|m| m.as_bool())
    }

    fn link(&self) -> Option<&str> {
        self.field("next")
            .or_else(|| self.field("links")?.get("next"))
            .or_else(|| self.field("next_url"))
            .and_then(|next| next.as_str())
            .filter(|link| link.starts_with(['?', '/']) || link.contains("://"))
    }
}

async fn collect_pages(
    endpoint: &str,
    mut response: reqwest::Response,
    headers: &HeaderMap,
    api_format: Option<&str>,
    include_non_chat_models: bool,
    known_secrets: &[String],
) -> Result<Vec<FetchedModel>, String> {
    let mut url = Url::parse(endpoint).map_err(|e| e.to_string())?;
    let mut seen = HashSet::new();
    let mut models = BTreeMap::new();
    let mut offset = 0;
    let mut probe = None;
    let mut page_number = 0;
    let mut raw_ids = HashSet::new();
    let mut last_id = String::new();
    let root = url.clone();
    let mut page_client = None;
    for _ in 0..MAX_MODEL_PAGES {
        if !seen.insert(url.clone()) {
            return Err("Model list pagination repeated the same cursor".into());
        }
        let link = next_link(response.headers());
        let page: ModelsResponse = response
            .json()
            .await
            .map_err(|e| format!("Failed to parse response: {}", e.without_url()))?;
        let count = page.page_len();
        let before = raw_ids.len();
        raw_ids.extend(page.data.iter().flatten().map(|item| item.id.clone()));
        let repeated = page.data.is_some() && before > 0 && raw_ids.len() == before;
        if !repeated {
            offset += count as u64;
            page_number += 1;
            if let Some(item) = page.data.as_ref().and_then(|data| data.last()) {
                last_id.clone_from(&item.id);
            }
        }
        let next = if page.has_more() == Some(false) {
            None
        } else if let Some(next) = link.as_deref().or_else(|| page.link()) {
            Some(linked_page(&root, next)?)
        } else {
            page.next_url(&url, api_format, offset)
        };
        let can_probe = page.data.is_some()
            && (count == 100 || (probe == Some(0) && count == 1000))
            && api_format.is_none()
            && page.has_more().is_none()
            && page.field("total").is_none()
            && page.field("total_count").is_none()
            && page.field("total_pages").is_none()
            && (page_number == 1 || probe.is_some());
        for model in models_from_response(page, api_format, include_non_chat_models) {
            models.entry(model.id.clone()).or_insert(model);
        }
        if next.is_none() && !can_probe {
            return Ok(models.into_values().collect());
        }
        let client = match &page_client {
            Some(client) => client,
            None => page_client.insert(crate::proxy::http_client::no_redirect_for_url(endpoint)?),
        };
        if let Some(next) = next {
            if repeated {
                return Err("Model list pagination did not advance".into());
            }
            url = next;
            probe = None;
            response = get_page(client, url.as_str(), headers).await?;
        } else {
            // Some relays silently cap /models at 100. Try one convention at a
            // time, then stick with the first one that advances the list.
            let mut attempt = match probe {
                Some(0) if !repeated => {
                    // A larger first page replaces the original 100 entries.
                    offset = count as u64;
                    page_number = 1;
                    1
                }
                Some(_) if repeated && page_number > 1 => {
                    return Ok(models.into_values().collect())
                }
                _ => probe.unwrap_or(0) + usize::from(repeated),
            };
            loop {
                let (key, value) = match attempt {
                    0 => ("limit", "1000".to_string()),
                    1 => ("after", last_id.clone()),
                    2 => ("after_id", last_id.clone()),
                    3 => ("offset", offset.to_string()),
                    4 => ("page", (page_number + 1).to_string()),
                    _ => return Ok(models.into_values().collect()),
                };
                url = with_params(&root, &[(key, &value)]);
                if !seen.contains(&url) {
                    response = get_page(client, url.as_str(), headers).await?;
                    if !matches!(response.status().as_u16(), 400 | 404 | 405 | 422) {
                        probe = Some(attempt);
                        break;
                    }
                }
                if page_number > 1 {
                    return Ok(models.into_values().collect());
                }
                attempt += 1;
            }
        }
        if !response.status().is_success() {
            let status = response.status();
            let body = redact_model_fetch_error_body(
                response.text().await.unwrap_or_default(),
                known_secrets,
            );
            return Err(format!("HTTP {status}: {body}"));
        }
    }
    Err("Too many pages in the model list".into())
}

fn redact_model_fetch_error_body(body: String, known_secrets: &[String]) -> String {
    truncate_body(crate::redact_known_secrets_strict(&body, known_secrets))
}

fn build_model_fetch_headers(
    api_key: &str,
    api_format: Option<&str>,
    user_agent: Option<&HeaderValue>,
    request_headers: Option<&BTreeMap<String, String>>,
) -> Result<HeaderMap, String> {
    let custom_count = request_headers.map_or(0, BTreeMap::len);
    if api_key.is_empty() && custom_count == 0 {
        return Err("API Key or request headers are required to fetch models".to_string());
    }
    if custom_count > MAX_REQUEST_HEADERS {
        return Err(format!(
            "Too many model-fetch request headers (maximum {MAX_REQUEST_HEADERS})"
        ));
    }

    let mut headers = HeaderMap::new();
    if !api_key.is_empty() {
        let (name, value) = match api_format {
            Some("anthropic-messages") => (
                HeaderName::from_static("x-api-key"),
                HeaderValue::from_str(api_key)
                    .map_err(|error| format!("Invalid API Key header value: {error}"))?,
            ),
            Some("google-generative-ai") => (
                HeaderName::from_static("x-goog-api-key"),
                HeaderValue::from_str(api_key)
                    .map_err(|error| format!("Invalid API Key header value: {error}"))?,
            ),
            _ => (
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {api_key}"))
                    .map_err(|error| format!("Invalid API Key header value: {error}"))?,
            ),
        };
        headers.insert(name, value);
    }
    // Anthropic 的 /v1/models 缺版本头会直接 400（#3738）
    if api_format == Some("anthropic-messages") {
        headers.insert(
            HeaderName::from_static("anthropic-version"),
            HeaderValue::from_static("2023-06-01"),
        );
    }

    if let Some(user_agent) = user_agent {
        headers.insert(USER_AGENT, user_agent.clone());
    }

    if let Some(request_headers) = request_headers {
        for (raw_name, raw_value) in request_headers {
            let name = raw_name.trim();
            if name.is_empty() || name.len() > MAX_HEADER_NAME_BYTES {
                return Err(format!("Invalid model-fetch header name: {raw_name}"));
            }
            if raw_value.len() > MAX_HEADER_VALUE_BYTES {
                return Err(format!("Model-fetch header value is too large: {name}"));
            }
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|error| format!("Invalid model-fetch header name {name}: {error}"))?;
            let value = HeaderValue::from_str(raw_value)
                .map_err(|error| format!("Invalid model-fetch header value for {name}: {error}"))?;
            headers.insert(name, value);
        }
    }

    // 兜底 User-Agent：reqwest 默认不发 UA，而前置 Cloudflare/WAF 的端点对
    // 无 UA 请求一律 403，且会被前端误读成「API Key 无效」（#7427）。
    // 供应商自定义 UA 与请求头里的 UA 都在上面 insert 过，优先级高于兜底。
    headers
        .entry(USER_AGENT)
        .or_insert_with(|| HeaderValue::from_static("cc-switch"));

    Ok(headers)
}

/// 构造「模型列表端点」的候选 URL 列表
///
/// 候选顺序：
/// 1. `models_url_override` 非空 → 只返回它
/// 2. baseURL 拼 `/v1/models`；若已以版本段 `/v{N}` 结尾（`/v1`、智谱
///    `/api/coding/paas/v4` 等），版本号已在路径里，改拼 `/models`
/// 3. 版本段非 `/v1`（如 `/v4`）时再追加 `/v1/models` 作为兜底次候选
/// 4. 若 baseURL 命中 [`KNOWN_COMPAT_SUFFIXES`]，剥离后缀再拼 `/v1/models`、`/models`
///
/// 结果已去重且保持首次出现顺序。
pub fn build_models_url_candidates(
    base_url: &str,
    is_full_url: bool,
    models_url_override: Option<&str>,
) -> Result<Vec<String>, String> {
    if let Some(raw) = models_url_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(vec![trimmed.to_string()]);
        }
    }

    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("Base URL is empty".to_string());
    }

    let mut candidates: Vec<String> = Vec::new();

    if is_full_url {
        if let Some(idx) = trimmed.find("/v1/") {
            candidates.push(format!("{}/v1/models", &trimmed[..idx]));
        } else if let Some(idx) = trimmed.rfind('/') {
            let root = &trimmed[..idx];
            if root.contains("://") && root.len() > root.find("://").unwrap() + 3 {
                candidates.push(format!("{root}/v1/models"));
            }
        }
        if candidates.is_empty() {
            return Err("Cannot derive models endpoint from full URL".to_string());
        }
        return Ok(candidates);
    }

    // baseURL 已以版本段 /v{N} 结尾时（如 `/v1`、智谱 `/api/coding/paas/v4`），
    // OpenAI 惯例的模型端点是 `{base}/models`，不能再补 `/v1`
    // （否则 .../coding/paas/v4/v1/models → 404）。
    if ends_with_version_segment(trimmed) {
        candidates.push(format!("{trimmed}/models"));
        // 版本段非 /v1 时，保留旧的 /v1/models 作为兜底次候选（正确路径已在前）。
        if !trimmed.ends_with("/v1") {
            candidates.push(format!("{trimmed}/v1/models"));
        }
    } else {
        candidates.push(format!("{trimmed}/v1/models"));
    }

    if let Some(stripped) = strip_compat_suffix(trimmed) {
        let root = stripped.trim_end_matches('/');
        if !root.is_empty() && root.contains("://") {
            candidates.push(format!("{root}/v1/models"));
            candidates.push(format!("{root}/models"));
            // 阿里云百炼 / 千问 Token Plan：`/apps/anthropic` 入口不提供 /v1/models，
            // 模型列表只在 OpenAI 兼容路径 `/compatible-mode/v1/models` 下。
            if trimmed.ends_with("/apps/anthropic") {
                candidates.push(format!("{root}/compatible-mode/v1/models"));
            }
        }
    }

    // 候选最多 4 条，线性去重即可，不值得上 HashSet。
    let mut unique: Vec<String> = Vec::with_capacity(candidates.len());
    for url in candidates {
        if !unique.iter().any(|u| u == &url) {
            unique.push(url);
        }
    }

    Ok(unique)
}

/// 截断响应体到 [`ERROR_BODY_MAX_CHARS`] 字符，避免 HTML 404 页占用错误串。
fn truncate_body(body: String) -> String {
    if body.chars().count() <= ERROR_BODY_MAX_CHARS {
        body
    } else {
        let mut s: String = body.chars().take(ERROR_BODY_MAX_CHARS).collect();
        s.push('…');
        s
    }
}

/// 若 baseURL 以任一已知兼容子路径结尾，返回剥离后的剩余部分；否则 `None`。
///
/// 依赖 [`KNOWN_COMPAT_SUFFIXES`] 按长度降序排列，确保最长前缀优先命中
/// （否则 `/anthropic` 会提前匹配掉 `/api/anthropic` 的场景）。
fn strip_compat_suffix(base_url: &str) -> Option<&str> {
    for suffix in KNOWN_COMPAT_SUFFIXES {
        if base_url.ends_with(*suffix) {
            return Some(&base_url[..base_url.len() - suffix.len()]);
        }
    }
    None
}

/// 判断 baseURL 是否以 OpenAI 风格的版本段 `/v{N}` 结尾（`N` 为一个或多个数字），
/// 例如 `/v1`、`.../paas/v4`。这类 URL 版本号已在路径中，模型端点应为
/// `{base}/models`，不能再补 `/v1`（智谱 Coding Plan 即 `.../coding/paas/v4`）。
fn ends_with_version_segment(url: &str) -> bool {
    let last = url.rsplit('/').next().unwrap_or("");
    last.strip_prefix('v')
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    async fn mock_list(
        handler: impl Fn(BTreeMap<String, String>) -> serde_json::Value + Send + Sync + Clone + 'static,
    ) -> Result<Vec<FetchedModel>, String> {
        use axum::{extract::Query, routing::get, Json, Router};
        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/v1/models", get(move |headers: HeaderMap, Query(params): Query<BTreeMap<String, String>>| async move {
            assert_eq!(headers[AUTHORIZATION], "Bearer test");
            assert_eq!(params["tenant"], "sample");
            Json(handler(params))
        }));
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let result = fetch_models(
            &base,
            "test",
            false,
            Some(&format!("{base}/v1/models?tenant=sample")),
            None,
            None,
            None,
            false,
        )
        .await;
        server.abort();
        result
    }

    #[tokio::test]
    async fn model_list_follows_raw_cursor_before_filter_and_deduplicates() {
        let models = mock_list(|params| {
            match params.get("after").map(String::as_str) {
                None => json!({"data":[{"id":"z","owned_by":"first"},{"id":"image/1+2","supported_endpoint_types":["image-generation"]}], "has_more":true}),
                Some("image/1+2") => json!({"data":[{"id":"z"},{"id":"a"}],"has_more":true,"last_id":"cursor&2"}),
                Some("cursor&2") => json!({"data":[{"id":"b"}],"has_more":false}),
                _ => panic!("wrong cursor"),
            }
        }).await.unwrap();
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["a", "b", "z"]
        );
        assert_eq!(models[2].owned_by.as_deref(), Some("first"));
    }

    #[tokio::test]
    async fn model_list_handles_silent_hundred_row_cap_and_unpaged_servers() {
        for mode in ["limit", "offset", "page", "after", "unpaged"] {
            let models = mock_list(move |params| {
                let number = |key: &str| params.get(key).and_then(|s| s.parse::<usize>().ok());
                let start = match mode {
                    "offset" => number("offset").unwrap_or(0),
                    "page" => 100 * (number("page").unwrap_or(1) - 1),
                    "after" => number("after").map_or(0, |n| n + 1),
                    _ => 0,
                };
                let limit = if mode == "limit" { number("limit").unwrap_or(100) } else { 100 };
                json!({"data":(start..(start+limit).min(237)).map(|n| json!({"id":n.to_string()})).collect::<Vec<_>>()})
            }).await.unwrap();
            let expected = if mode == "unpaged" { 100 } else { 237 };
            assert_eq!(models.len(), expected, "{mode}");
            assert!(models.iter().any(|m| m.id == (expected - 1).to_string()));
        }
    }

    #[tokio::test]
    async fn model_list_uses_same_endpoint_for_links_and_preserves_existing_params() {
        let mut headers = HeaderMap::new();
        headers.insert(
            reqwest::header::LINK,
            HeaderValue::from_static(
                "</v1/models?page=1>; rel=\"prev\", </v1/models?page=3>; rel=\"next\"",
            ),
        );
        assert_eq!(next_link(&headers).as_deref(), Some("/v1/models?page=3"));
        let rows = mock_list(|params| match params.get("page").map(String::as_str) {
            None => json!({"data":[{"id":"a"}],"links":{"next":"?page=2"}}),
            Some("2") => json!({"data":[{"id":"b"}],"next":"/v1/models?page=3"}),
            Some("3") => json!({"data":[{"id":"c"}]}),
            _ => panic!("unexpected page"),
        })
        .await
        .unwrap();
        assert_eq!(rows.len(), 3);
        let broken =
            mock_list(|_| json!({"data":[],"next":"https://other.example/v1/models?page=2"})).await;
        assert!(broken.unwrap_err().contains("original endpoint"));
    }

    #[tokio::test]
    async fn model_list_honors_explicit_tokens_numbers_and_limits() {
        for mode in ["cursor", "token", "page", "offset", "after_id"] {
            let rows = mock_list(move |params| {
                let (key, value) = match mode {
                    "cursor" => ("cursor", "a+b"),
                    "token" => ("pageToken", "a+b"),
                    "page" => ("page", "2"),
                    "offset" => ("offset", "1"),
                    _ => ("after_id", "a"),
                };
                if params.get(key).map(String::as_str) == Some(value) {
                    return json!({"data":[{"id":"b"}], "has_more":false});
                }
                match mode {
                    "cursor" => json!({"data":[{"id":"a"}], "next_cursor":"a+b"}),
                    "token" => json!({"data":[{"id":"a"}], "nextPageToken":"a+b"}),
                    "page" => json!({"data":[{"id":"a"}], "pagination":{"page":1,"total_pages":2}}),
                    "offset" => json!({"data":[{"id":"a"}], "total":2, "offset":0}),
                    _ => json!({"data":[{"id":"a"}], "first_id":"a","last_id":"a","has_more":true}),
                }
            })
            .await
            .unwrap();
            assert_eq!(rows.len(), 2, "{mode}");
        }
    }

    #[tokio::test]
    async fn model_list_stops_on_broken_pagination_instead_of_reporting_partial_success() {
        let result = mock_list(|_| json!({"data":[{"id":"a"}], "next_cursor":"unchanged"})).await;
        assert!(result.unwrap_err().contains("pagination"));
    }

    #[test]
    fn model_fetch_headers_follow_pi_api_format() {
        let anthropic =
            build_model_fetch_headers("anthropic-key", Some("anthropic-messages"), None, None)
                .unwrap();
        assert_eq!(anthropic["x-api-key"], "anthropic-key");
        assert_eq!(anthropic["anthropic-version"], "2023-06-01");
        assert!(!anthropic.contains_key(AUTHORIZATION));

        let google =
            build_model_fetch_headers("google-key", Some("google-generative-ai"), None, None)
                .unwrap();
        assert_eq!(google["x-goog-api-key"], "google-key");
        assert!(!google.contains_key(AUTHORIZATION));

        let openai =
            build_model_fetch_headers("openai-key", Some("openai-responses"), None, None).unwrap();
        assert_eq!(openai[AUTHORIZATION], "Bearer openai-key");
    }

    #[test]
    fn model_fetch_headers_default_user_agent_when_unset() {
        // #7427：无 User-Agent 的请求会被前置 Cloudflare/WAF 的端点一律 403，
        // 且被前端误读成「API Key 无效」。未配置任何 UA 时补默认值。
        let headers = build_model_fetch_headers("key", None, None, None).unwrap();
        assert_eq!(headers[USER_AGENT], "cc-switch");

        // 纯请求头鉴权（无 api_key）同样要带默认 UA。
        let header_only = BTreeMap::from([("Authorization".to_string(), "Token x".to_string())]);
        let headers = build_model_fetch_headers("", None, None, Some(&header_only)).unwrap();
        assert_eq!(headers[USER_AGENT], "cc-switch");
    }

    #[test]
    fn model_fetch_headers_keep_explicit_user_agent_priority() {
        // 供应商自定义 UA 优先于默认值；请求头里的 UA 优先于两者。
        let custom = HeaderValue::from_str("my-agent/1.0").unwrap();
        let headers = build_model_fetch_headers("key", None, Some(&custom), None).unwrap();
        assert_eq!(headers[USER_AGENT], "my-agent/1.0");

        let request_headers =
            BTreeMap::from([("User-Agent".to_string(), "header-agent/2.0".to_string())]);
        let headers =
            build_model_fetch_headers("key", None, Some(&custom), Some(&request_headers)).unwrap();
        assert_eq!(headers[USER_AGENT], "header-agent/2.0");
    }

    #[test]
    fn model_fetch_headers_allow_validated_header_only_auth_and_overrides() {
        let custom = BTreeMap::from([
            ("Authorization".to_string(), "Token literal".to_string()),
            ("X-Tenant".to_string(), "tenant-a".to_string()),
        ]);
        let headers =
            build_model_fetch_headers("", Some("openai-completions"), None, Some(&custom)).unwrap();
        assert_eq!(headers[AUTHORIZATION], "Token literal");
        assert_eq!(headers["x-tenant"], "tenant-a");

        let override_default =
            BTreeMap::from([("x-api-key".to_string(), "header-managed-key".to_string())]);
        let headers = build_model_fetch_headers(
            "provider-key",
            Some("anthropic-messages"),
            None,
            Some(&override_default),
        )
        .unwrap();
        assert_eq!(headers["x-api-key"], "header-managed-key");
    }

    #[test]
    fn model_fetch_headers_reject_invalid_or_missing_credentials() {
        assert!(build_model_fetch_headers("", None, None, None).is_err());
        let invalid = BTreeMap::from([("bad header".to_string(), "literal-value".to_string())]);
        assert!(build_model_fetch_headers("", None, None, Some(&invalid)).is_err());
    }

    #[test]
    fn model_fetch_error_body_redacts_known_header_credentials() {
        let secrets = vec![
            "short".to_string(),
            "Bearer literal-header-secret".to_string(),
        ];
        let body = redact_model_fetch_error_body(
            "invalid short / Bearer literal-header-secret".to_string(),
            &secrets,
        );
        assert_eq!(body, "invalid [REDACTED] / [REDACTED]");
    }

    #[test]
    fn test_candidates_plain_root() {
        let c = build_models_url_candidates("https://api.siliconflow.cn", false, None).unwrap();
        assert_eq!(c, vec!["https://api.siliconflow.cn/v1/models"]);
    }

    #[test]
    fn test_candidates_trailing_slash() {
        let c = build_models_url_candidates("https://api.example.com/", false, None).unwrap();
        assert_eq!(c, vec!["https://api.example.com/v1/models"]);
    }

    #[test]
    fn test_candidates_with_v1() {
        let c = build_models_url_candidates("https://api.example.com/v1", false, None).unwrap();
        assert_eq!(c, vec!["https://api.example.com/v1/models"]);
    }

    #[test]
    fn test_candidates_zhipu_coding_paas_v4() {
        // 智谱 Coding Plan 端点以 /v4 版本段结尾：模型端点是 {base}/models，
        // 正确路径必须排在 .../v4/v1/models（404）之前。
        let c =
            build_models_url_candidates("https://open.bigmodel.cn/api/coding/paas/v4", false, None)
                .unwrap();
        assert_eq!(
            c,
            vec![
                "https://open.bigmodel.cn/api/coding/paas/v4/models",
                "https://open.bigmodel.cn/api/coding/paas/v4/v1/models",
            ]
        );
    }

    #[test]
    fn test_candidates_zai_coding_paas_v4() {
        let c = build_models_url_candidates("https://api.z.ai/api/coding/paas/v4", false, None)
            .unwrap();
        assert_eq!(
            c,
            vec![
                "https://api.z.ai/api/coding/paas/v4/models",
                "https://api.z.ai/api/coding/paas/v4/v1/models",
            ]
        );
    }

    #[test]
    fn test_ends_with_version_segment() {
        assert!(ends_with_version_segment("https://x.com/v1"));
        assert!(ends_with_version_segment(
            "https://open.bigmodel.cn/api/coding/paas/v4"
        ));
        assert!(ends_with_version_segment("https://x.com/v10"));
        assert!(!ends_with_version_segment("https://x.com/api"));
        assert!(!ends_with_version_segment("https://x.com/vX"));
        assert!(!ends_with_version_segment("https://x.com/models"));
        assert!(!ends_with_version_segment("https://api.siliconflow.cn"));
    }

    #[test]
    fn test_candidates_full_url() {
        let c = build_models_url_candidates(
            "https://proxy.example.com/v1/chat/completions",
            true,
            None,
        )
        .unwrap();
        assert_eq!(c, vec!["https://proxy.example.com/v1/models"]);
    }

    #[test]
    fn test_candidates_empty() {
        assert!(build_models_url_candidates("", false, None).is_err());
    }

    #[test]
    fn test_candidates_override_returns_single() {
        let c = build_models_url_candidates(
            "https://api.deepseek.com/anthropic",
            false,
            Some("https://api.deepseek.com/models"),
        )
        .unwrap();
        assert_eq!(c, vec!["https://api.deepseek.com/models"]);
    }

    #[test]
    fn test_candidates_override_empty_falls_through() {
        let c =
            build_models_url_candidates("https://api.siliconflow.cn", false, Some("   ")).unwrap();
        assert_eq!(c, vec!["https://api.siliconflow.cn/v1/models"]);
    }

    #[test]
    fn test_candidates_deepseek_strip_anthropic() {
        let c =
            build_models_url_candidates("https://api.deepseek.com/anthropic", false, None).unwrap();
        assert_eq!(
            c,
            vec![
                "https://api.deepseek.com/anthropic/v1/models",
                "https://api.deepseek.com/v1/models",
                "https://api.deepseek.com/models",
            ]
        );
    }

    #[test]
    fn test_candidates_zhipu_strip_api_anthropic() {
        let c = build_models_url_candidates("https://open.bigmodel.cn/api/anthropic", false, None)
            .unwrap();
        assert_eq!(
            c,
            vec![
                "https://open.bigmodel.cn/api/anthropic/v1/models",
                "https://open.bigmodel.cn/v1/models",
                "https://open.bigmodel.cn/models",
            ]
        );
    }

    #[test]
    fn test_candidates_bailian_strip_apps_anthropic() {
        let c = build_models_url_candidates(
            "https://dashscope.aliyuncs.com/apps/anthropic",
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "https://dashscope.aliyuncs.com/apps/anthropic/v1/models",
                "https://dashscope.aliyuncs.com/v1/models",
                "https://dashscope.aliyuncs.com/models",
                "https://dashscope.aliyuncs.com/compatible-mode/v1/models",
            ]
        );
    }

    #[test]
    fn test_candidates_qianwen_token_plan_compatible_mode() {
        let c = build_models_url_candidates(
            "https://token-plan.maas.qianwenaiapi.com/apps/anthropic/",
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            c.last().map(String::as_str),
            Some("https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1/models")
        );
    }

    #[test]
    fn test_candidates_plain_anthropic_suffix_skips_compatible_mode() {
        let c =
            build_models_url_candidates("https://api.example.com/anthropic", false, None).unwrap();
        assert!(!c.iter().any(|u| u.contains("compatible-mode")));
    }

    #[test]
    fn test_candidates_stepfun_strip_step_plan() {
        let c =
            build_models_url_candidates("https://api.stepfun.com/step_plan", false, None).unwrap();
        assert_eq!(
            c,
            vec![
                "https://api.stepfun.com/step_plan/v1/models",
                "https://api.stepfun.com/v1/models",
                "https://api.stepfun.com/models",
            ]
        );
    }

    #[test]
    fn test_candidates_doubao_strip_api_coding() {
        let c = build_models_url_candidates(
            "https://ark.cn-beijing.volces.com/api/coding",
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "https://ark.cn-beijing.volces.com/api/coding/v1/models",
                "https://ark.cn-beijing.volces.com/v1/models",
                "https://ark.cn-beijing.volces.com/models",
            ]
        );
    }

    #[test]
    fn test_candidates_rightcode_strip_claude() {
        let c = build_models_url_candidates("https://www.right.codes/claude", false, None).unwrap();
        assert_eq!(
            c,
            vec![
                "https://www.right.codes/claude/v1/models",
                "https://www.right.codes/v1/models",
                "https://www.right.codes/models",
            ]
        );
    }

    #[test]
    fn test_candidates_longer_suffix_wins() {
        // baseURL 以 /api/anthropic 结尾时，应剥离整个 /api/anthropic，
        // 而不是只剥离 /anthropic（那样会得到残缺的 https://.../api 根）。
        let c = build_models_url_candidates("https://api.z.ai/api/anthropic", false, None).unwrap();
        assert_eq!(
            c,
            vec![
                "https://api.z.ai/api/anthropic/v1/models",
                "https://api.z.ai/v1/models",
                "https://api.z.ai/models",
            ]
        );
    }

    #[test]
    fn test_candidates_no_suffix_no_strip() {
        let c = build_models_url_candidates("https://openrouter.ai/api", false, None).unwrap();
        assert_eq!(c, vec!["https://openrouter.ai/api/v1/models"]);
    }

    #[test]
    fn test_candidates_deduplicate() {
        // 虚构 case：baseURL 就是 "scheme://host"，剥不出子路径，应只有一个候选。
        let c = build_models_url_candidates("https://host.example.com", false, None).unwrap();
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn test_parse_response() {
        let json = r#"{"object":"list","data":[{"id":"gpt-4","object":"model","owned_by":"openai"},{"id":"claude-3-sonnet","object":"model","owned_by":"anthropic"}]}"#;
        let resp: ModelsResponse = serde_json::from_str(json).unwrap();
        let data = resp.data.unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[0].id, "gpt-4");
        assert_eq!(data[0].owned_by.as_deref(), Some("openai"));
        assert_eq!(data[1].id, "claude-3-sonnet");
    }

    #[test]
    fn test_parse_response_no_owned_by() {
        let json = r#"{"object":"list","data":[{"id":"my-model","object":"model"}]}"#;
        let resp: ModelsResponse = serde_json::from_str(json).unwrap();
        let data = resp.data.unwrap();
        assert_eq!(data[0].id, "my-model");
        assert!(data[0].owned_by.is_none());
    }

    #[test]
    fn test_non_chat_models_filtered_by_endpoint_types() {
        // #10026：new-api 系中转站用 supported_endpoint_types 标主接口类型。
        let json = r#"{"data":[
            {"id":"deepseek-flash","supported_endpoint_types":["openai"]},
            {"id":"gemini-nano-banana-2.1","supported_endpoint_types":["image-generation","gemini","openai"]},
            {"id":"dreamina-seedance-2-5-260628","supported_endpoint_types":["openai-video"]},
            {"id":"text-embedding-3-small","supported_endpoint_types":["embeddings"]},
            {"id":"claude-sonnet","supported_endpoint_types":["anthropic","openai"]},
            {"id":"plain-model"},
            {"id":"empty-types","supported_endpoint_types":[]},
            {"id":"odd-shape","supported_endpoint_types":"image-generation"}
        ]}"#;
        let ids = |include: bool| -> Vec<String> {
            let resp: ModelsResponse = serde_json::from_str(json).unwrap();
            data_models(resp.data.unwrap(), include)
                .into_iter()
                .map(|m| m.id)
                .collect()
        };
        assert_eq!(
            ids(false),
            vec![
                "deepseek-flash",
                "claude-sonnet",
                "plain-model",
                "empty-types",
                "odd-shape"
            ]
        );
        // #10129：WorkBuddy 要用第三方生图模型，选择保留时一个不滤。
        assert_eq!(ids(true).len(), 8);
        assert!(ids(true).contains(&"gemini-nano-banana-2.1".to_string()));
    }

    #[test]
    fn test_parse_response_empty_data() {
        let json = r#"{"object":"list","data":[]}"#;
        let resp: ModelsResponse = serde_json::from_str(json).unwrap();
        assert!(resp.data.unwrap().is_empty());
    }

    #[test]
    fn test_parse_response_with_non_zhipu_models_field() {
        // 回归 #7593：部分供应商的 /models 响应在标准 `data` 之外还附带顶层
        // `models` 字段（条目为 OpenAI 风格的 {id, ...}，无 slug）。整个响应
        // 的反序列化不应因此失败。
        let json = r#"{
            "data": [
                {"id": "model-a", "name": "model-a", "max_tokens": 32000, "context_window": 400000},
                {"id": "model-b", "name": "model-b", "max_tokens": 32000, "context_window": 1000000}
            ],
            "models": [
                {"id": "model-a", "name": "model-a", "max_tokens": 32000, "context_window": 400000},
                {"id": "model-b", "name": "model-b", "max_tokens": 32000, "context_window": 1000000}
            ],
            "success": true
        }"#;
        let resp: ModelsResponse = serde_json::from_str(json).unwrap();
        let data = resp.data.unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[0].id, "model-a");
        assert_eq!(data[1].id, "model-b");
    }

    #[test]
    fn agy_google_model_catalog_keeps_other_protocol_ids() {
        let models = catalog_model_ids(
            Some(serde_json::json!([
                {"name":"models/gemini-test"}, {"id":"models/custom-id"},
                {"slug":"slug","name":"models/ignored"}, {"name":"Display name"}
            ])),
            false,
        );
        assert_eq!(models, ["gemini-test", "models/custom-id", "slug"]);
    }

    #[test]
    fn gemini_protocol_accepts_new_api_names_without_models_prefix() {
        // New API 的 GET /v1beta/models：name 不带 models/ 前缀，其余字段多为 null
        let json = r#"{"models": [
            {"name": "gemini-b", "baseModelId": null, "displayName": "gemini-b",
             "supportedGenerationMethods": null},
            {"name": "models/gemini-a", "displayName": "Gemini A"},
            {"name": "models/"}, {"name": ""}, {"name": null}
        ], "nextPageToken": null}"#;
        let ids = |api_format| {
            let resp: ModelsResponse = serde_json::from_str(json).unwrap();
            models_from_response(resp, api_format, false)
                .into_iter()
                .map(|m| m.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(Some("google-generative-ai")), ["gemini-a", "gemini-b"]);
        // 其他协议不变：没有前缀的 name 可能只是显示名
        assert_eq!(ids(None), ["gemini-a"]);
    }

    #[test]
    fn test_catalog_model_ids_slug_then_id() {
        // `models` 条目解析：slug 优先，回退 id，两者皆缺时跳过。
        let json = r#"{"models": [
            {"slug": "glm-4.7"},
            {"id": "openai-shaped"},
            {"name": "neither-slug-nor-id"},
            {}
        ]}"#;
        let resp: ModelsResponse = serde_json::from_str(json).unwrap();
        let ids = catalog_model_ids(resp.models, false);
        assert_eq!(
            ids,
            vec!["glm-4.7".to_string(), "openai-shaped".to_string()]
        );
    }

    #[test]
    fn test_parse_response_tolerates_any_models_shape() {
        // #7593：data 合法时，任意形状的 models 都不能让整体解析失败
        for models in [
            r#"["a","b"]"#,
            r#"{"count":1}"#,
            "2",
            r#"[{"slug":"glm","id":123}]"#,
            r#"[{"slug":1}]"#,
        ] {
            let json = format!(r#"{{"data":[{{"id":"model-a"}}],"models":{models}}}"#);
            let resp: ModelsResponse = serde_json::from_str(&json).unwrap();
            assert_eq!(resp.data.unwrap()[0].id, "model-a");
        }
        // 无 data 时：非字符串 id 跳过，slug 照常可用
        let resp: ModelsResponse =
            serde_json::from_str(r#"{"models":[{"slug":"glm","id":123}]}"#).unwrap();
        assert_eq!(
            catalog_model_ids(resp.models, false),
            vec!["glm".to_string()]
        );
    }
}
