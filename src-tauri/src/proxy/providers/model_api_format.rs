//! Request-local upstream protocol selection after model mapping.

use crate::provider::Provider;
use std::collections::BTreeMap;

pub(crate) fn supported_format(value: &str) -> Option<&'static str> {
    match value {
        "anthropic" => Some("anthropic"),
        "openai_chat" => Some("openai_chat"),
        "openai_responses" => Some("openai_responses"),
        "gemini_native" => Some("gemini_native"),
        _ => None,
    }
}

pub(crate) fn format_for_model(
    formats: Option<&BTreeMap<String, String>>,
    model: &str,
) -> Option<&'static str> {
    let model = super::super::model_mapper::strip_one_m_suffix_for_upstream(model.trim());
    formats?
        .get(model)
        .and_then(|format| supported_format(format))
}

fn ordinary_provider(provider: &Provider) -> bool {
    // Managed services negotiate their own protocol; user overrides must not
    // change OAuth or Copilot transport invariants.
    if provider.is_github_copilot()
        || provider.is_codex_oauth()
        || provider.is_xai_oauth()
        || provider.has_official_category()
    {
        return false;
    }
    true
}

pub(crate) fn overrides(provider: &Provider) -> Option<&BTreeMap<String, String>> {
    if !ordinary_provider(provider) {
        return None;
    }
    provider.meta.as_ref()?.model_api_formats.as_ref()
}

pub(crate) fn automatic(provider: &Provider) -> bool {
    ordinary_provider(provider)
        && provider
            .meta
            .as_ref()
            .and_then(|meta| meta.auto_model_api_format)
            == Some(true)
}

pub(crate) fn automatic_format(model: &str) -> &'static str {
    let model = super::super::model_mapper::strip_one_m_suffix_for_upstream(model.trim())
        .to_ascii_lowercase();
    if model.starts_with("gemini") {
        "gemini_native"
    } else if model.starts_with("gpt") {
        "openai_responses"
    } else {
        "openai_chat"
    }
}

pub(crate) fn resolved_format(provider: &Provider, model: &str) -> Option<&'static str> {
    format_for_model(overrides(provider), model)
        .or_else(|| automatic(provider).then(|| automatic_format(model)))
}

pub(crate) fn automatic_streaming_chat(provider: &Provider, model: &str) -> bool {
    automatic(provider)
        && format_for_model(overrides(provider), model).is_none()
        && automatic_format(model) == "openai_chat"
}

pub(crate) fn catalog_formats(provider: &Provider) -> Option<BTreeMap<String, String>> {
    if !ordinary_provider(provider) {
        return None;
    }
    let mut formats = overrides(provider).cloned().unwrap_or_default();
    if automatic(provider) {
        let config = provider
            .settings_config
            .get("config")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        for model in crate::codex_config::codex_published_models(&provider.settings_config, config)
        {
            if let Some(format) = resolved_format(provider, &model) {
                let model = super::super::model_mapper::strip_one_m_suffix_for_upstream(&model);
                formats.insert(model.to_string(), format.to_string());
            }
        }
    }
    (!formats.is_empty()).then_some(formats)
}

pub(crate) fn request_provider(provider: &Provider, model: Option<&str>) -> Option<Provider> {
    let format = resolved_format(provider, model?)?;
    let mut resolved = provider.clone();
    resolved
        .meta
        .get_or_insert_with(Default::default)
        .api_format = Some(format.to_string());
    Some(resolved)
}

pub(crate) fn has_overrides(provider: &Provider) -> bool {
    automatic(provider)
        || overrides(provider).is_some_and(|formats| {
            formats
                .values()
                .any(|format| supported_format(format).is_some())
        })
}

pub(crate) fn full_url_conflict(provider: &Provider) -> bool {
    provider.meta.as_ref().and_then(|meta| meta.is_full_url) == Some(true)
        && has_overrides(provider)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ProviderMeta;
    use serde_json::json;

    fn gateway() -> Provider {
        let mut provider = Provider::with_id("gateway".into(), "Gateway".into(), json!({}), None);
        provider.meta = Some(
            serde_json::from_value::<ProviderMeta>(json!({
                "apiFormat": "openai_responses",
                "modelApiFormats": {
                    "chat-model": "openai_chat",
                    "messages-model": "anthropic",
                    "future-model": "future_protocol"
                }
            }))
            .unwrap(),
        );
        provider
    }

    #[test]
    fn model_api_formats_resolve_normalized_model_and_inherit_unknown() {
        let provider = gateway();
        assert_eq!(
            format_for_model(overrides(&provider), " messages-model[1M] "),
            Some("anthropic")
        );
        assert_eq!(format_for_model(overrides(&provider), "future-model"), None);
        assert!(request_provider(&provider, Some("missing")).is_none());
        let serialized = serde_json::to_value(provider.meta.as_ref().unwrap()).unwrap();
        assert_eq!(
            serialized["modelApiFormats"]["future-model"],
            "future_protocol"
        );
    }

    #[test]
    fn model_api_formats_automatic_prefixes_and_explicit_overrides() {
        let mut provider = gateway();
        assert_eq!(resolved_format(&provider, "gemini-3-pro"), None);
        provider.meta.as_mut().unwrap().auto_model_api_format = Some(true);
        for (model, expected) in [
            ("gemini-3-pro[1M]", "gemini_native"),
            ("GEMINI-3-flash", "gemini_native"),
            ("gpt-5.5", "openai_responses"),
            ("GPT-6", "openai_responses"),
            ("deepseek-model", "openai_chat"),
        ] {
            assert_eq!(resolved_format(&provider, model), Some(expected));
        }
        provider
            .meta
            .as_mut()
            .unwrap()
            .model_api_formats
            .as_mut()
            .unwrap()
            .insert("gemini-3-pro".into(), "openai_chat".into());
        assert_eq!(
            resolved_format(&provider, "gemini-3-pro"),
            Some("openai_chat")
        );
        assert!(!automatic_streaming_chat(&provider, "gemini-3-pro"));
        assert!(automatic_streaming_chat(&provider, "deepseek-model"));
        provider.settings_config = json!({"modelCatalog": {"models": [
            {"model": "gemini-3-pro"}, {"model": "gpt-5.5"}, {"model": "other-model"}
        ]}});
        let formats = catalog_formats(&provider).unwrap();
        assert_eq!(formats["gemini-3-pro"], "openai_chat");
        assert_eq!(formats["gpt-5.5"], "openai_responses");
        assert_eq!(formats["other-model"], "openai_chat");
    }

    #[test]
    fn model_api_formats_keep_concurrent_requests_and_default_isolated() {
        let provider = gateway();
        let chat = request_provider(&provider, Some("chat-model")).unwrap();
        let messages = request_provider(&provider, Some("messages-model")).unwrap();
        assert_eq!(
            chat.meta.unwrap().api_format.as_deref(),
            Some("openai_chat")
        );
        assert_eq!(
            messages.meta.unwrap().api_format.as_deref(),
            Some("anthropic")
        );
        assert_eq!(
            provider.meta.unwrap().api_format.as_deref(),
            Some("openai_responses")
        );
    }

    #[test]
    fn model_api_formats_ignore_managed_providers_and_detect_full_url() {
        let mut provider = gateway();
        provider.meta.as_mut().unwrap().is_full_url = Some(true);
        assert!(full_url_conflict(&provider));
        provider.meta.as_mut().unwrap().provider_type = Some("github_copilot".into());
        assert!(request_provider(&provider, Some("chat-model")).is_none());
        assert!(!full_url_conflict(&provider));
    }
}
