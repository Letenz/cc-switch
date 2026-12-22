//! Gemini tool schema helpers.
//!
//! Gemini `FunctionDeclaration` supports two schema channels:
//! - `parameters`: a restricted `Schema` subset
//! - `parametersJsonSchema`: richer JSON Schema via arbitrary JSON `Value`
//!
//! Anthropic tool schemas are closer to JSON Schema, so we choose the richer
//! channel when unsupported `Schema` fields are present.

use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashSet};

#[derive(Debug, Clone, PartialEq)]
pub enum GeminiFunctionParameters {
    Schema(Value),
    JsonSchema(Value),
}

pub fn build_gemini_function_parameters(input_schema: Value) -> GeminiFunctionParameters {
    let mut schema = ensure_object_schema(normalize_json_schema(input_schema));
    break_required_ref_loops(&mut schema);

    if requires_parameters_json_schema(&schema) {
        GeminiFunctionParameters::JsonSchema(schema)
    } else {
        GeminiFunctionParameters::Schema(to_gemini_schema(schema))
    }
}

/// Vertex AI rejects FunctionDeclarations whose `parameters` schema lacks an
/// explicit `type: "object"`, returning:
///
/// > functionDeclaration parameters schema should be of type OBJECT.
///
/// Anthropic tools sometimes arrive with empty or type-less `input_schema`
/// (e.g. no-argument tools like Claude Code's `TodoRead`). Normalize those to
/// `{type: "object", properties: {}}` so the Gemini upstream accepts them.
///
/// References: google-gemini/generative-ai-python#423, BerriAI/litellm#5055.
fn ensure_object_schema(schema: Value) -> Value {
    match schema {
        Value::Object(mut obj) => {
            obj.entry("type".to_string())
                .or_insert_with(|| json!("object"));
            if obj.get("type").and_then(|v| v.as_str()) == Some("object") {
                obj.entry("properties".to_string())
                    .or_insert_with(|| json!({}));
            }
            Value::Object(obj)
        }
        other => other,
    }
}

fn normalize_json_schema(schema: Value) -> Value {
    match schema {
        Value::Object(mut obj) => {
            obj.remove("$schema");
            obj.remove("$id");

            if let Some(properties) = obj
                .get_mut("properties")
                .and_then(|value| value.as_object_mut())
            {
                for value in properties.values_mut() {
                    *value = normalize_json_schema(value.clone());
                }
            }

            for key in [
                "$defs",
                "definitions",
                "patternProperties",
                "dependentSchemas",
            ] {
                if let Some(map) = obj.get_mut(key).and_then(|value| value.as_object_mut()) {
                    for value in map.values_mut() {
                        *value = normalize_json_schema(value.clone());
                    }
                }
            }

            if let Some(items) = obj.get_mut("items") {
                *items = normalize_json_schema(items.clone());
            }

            for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
                if let Some(values) = obj.get_mut(key).and_then(|value| value.as_array_mut()) {
                    for value in values.iter_mut() {
                        *value = normalize_json_schema(value.clone());
                    }
                }
            }

            for key in [
                "not",
                "if",
                "then",
                "else",
                "additionalProperties",
                "unevaluatedProperties",
                "additionalItems",
                "unevaluatedItems",
                "contains",
            ] {
                if let Some(value) = obj.get_mut(key) {
                    *value = normalize_json_schema(value.clone());
                }
            }

            Value::Object(obj)
        }
        Value::Array(values) => {
            Value::Array(values.into_iter().map(normalize_json_schema).collect())
        }
        other => other,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PathSegment {
    Key(String),
    Index(usize),
}

fn escape_json_pointer_token(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

fn format_pointer(path: &[PathSegment]) -> String {
    let mut out = String::new();
    for seg in path {
        out.push('/');
        match seg {
            PathSegment::Key(key) => out.push_str(&escape_json_pointer_token(key)),
            PathSegment::Index(idx) => out.push_str(&idx.to_string()),
        }
    }
    out
}

fn parse_local_ref_pointer(ref_str: &str) -> Option<&str> {
    if ref_str == "#" {
        Some("")
    } else {
        ref_str
            .strip_prefix('#')
            .filter(|rest| rest.starts_with('/'))
    }
}

fn contains_any_ref(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            if map.get("$ref").and_then(Value::as_str).is_some() {
                return true;
            }
            map.values().any(contains_any_ref)
        }
        Value::Array(items) => items.iter().any(contains_any_ref),
        _ => false,
    }
}

fn is_explicitly_nullable(schema: &Value) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    if obj.get("nullable") == Some(&Value::Bool(true)) {
        return true;
    }
    match obj.get("type") {
        Some(Value::String(t)) if t == "null" => return true,
        Some(Value::Array(types)) if types.iter().any(|t| t.as_str() == Some("null")) => {
            return true;
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(key).and_then(Value::as_array) {
            if branches.iter().any(|branch| {
                branch
                    .as_object()
                    .and_then(|b| b.get("type"))
                    .and_then(Value::as_str)
                    == Some("null")
            }) {
                return true;
            }
        }
    }
    false
}

fn has_positive_min_items(obj: &Map<String, Value>) -> bool {
    obj.get("minItems")
        .and_then(Value::as_u64)
        .is_some_and(|n| n >= 1)
}

fn collect_definition_pointers(
    node: &Value,
    current_path: &mut Vec<PathSegment>,
    defs: &mut BTreeSet<String>,
) {
    let Some(obj) = node.as_object() else {
        return;
    };
    for key in ["$defs", "definitions"] {
        if let Some(map) = obj.get(key).and_then(Value::as_object) {
            current_path.push(PathSegment::Key(key.to_string()));
            for (name, child) in map {
                current_path.push(PathSegment::Key(name.clone()));
                defs.insert(format_pointer(current_path));
                collect_definition_pointers(child, current_path, defs);
                current_path.pop();
            }
            current_path.pop();
        }
    }
}

/// Collects all local `$ref` nodes reachable from `node` without crossing a
/// boundary that Gemini accepts for recursive schemas (optional property,
/// explicitly nullable property, or potentially-zero-length array `items`).
fn collect_unsafe_refs(
    node: &Value,
    current_path: &mut Vec<PathSegment>,
    out: &mut Vec<(Vec<PathSegment>, String)>,
) {
    let Some(obj) = node.as_object() else {
        return;
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if let Some(pointer) = parse_local_ref_pointer(ref_str) {
            out.push((current_path.clone(), pointer.to_string()));
        }
    }

    if let Some(properties) = obj.get("properties").and_then(Value::as_object) {
        let required: HashSet<&str> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        current_path.push(PathSegment::Key("properties".to_string()));
        for (prop_name, prop_schema) in properties {
            if !required.contains(prop_name.as_str()) || is_explicitly_nullable(prop_schema) {
                continue;
            }
            current_path.push(PathSegment::Key(prop_name.clone()));
            collect_unsafe_refs(prop_schema, current_path, out);
            current_path.pop();
        }
        current_path.pop();
    }

    if let Some(items) = obj.get("items") {
        let safe_array_items = items.is_object() && !has_positive_min_items(obj);
        if !safe_array_items {
            current_path.push(PathSegment::Key("items".to_string()));
            match items {
                Value::Array(tuple) => {
                    for (idx, item) in tuple.iter().enumerate() {
                        current_path.push(PathSegment::Index(idx));
                        collect_unsafe_refs(item, current_path, out);
                        current_path.pop();
                    }
                }
                _ => collect_unsafe_refs(items, current_path, out),
            }
            current_path.pop();
        }
    }

    if has_positive_min_items(obj) {
        if let Some(prefix_items) = obj.get("prefixItems").and_then(Value::as_array) {
            current_path.push(PathSegment::Key("prefixItems".to_string()));
            for (idx, item) in prefix_items.iter().enumerate() {
                current_path.push(PathSegment::Index(idx));
                collect_unsafe_refs(item, current_path, out);
                current_path.pop();
            }
            current_path.pop();
        }
    }

    for key in [
        "additionalProperties",
        "unevaluatedProperties",
        "additionalItems",
        "unevaluatedItems",
        "contains",
        "not",
        "if",
        "then",
        "else",
    ] {
        if let Some(child) = obj.get(key) {
            current_path.push(PathSegment::Key(key.to_string()));
            collect_unsafe_refs(child, current_path, out);
            current_path.pop();
        }
    }

    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = obj.get(key).and_then(Value::as_array) {
            current_path.push(PathSegment::Key(key.to_string()));
            for (idx, branch) in branches.iter().enumerate() {
                current_path.push(PathSegment::Index(idx));
                collect_unsafe_refs(branch, current_path, out);
                current_path.pop();
            }
            current_path.pop();
        }
    }

    for key in ["patternProperties", "dependentSchemas"] {
        if let Some(map) = obj.get(key).and_then(Value::as_object) {
            current_path.push(PathSegment::Key(key.to_string()));
            for (name, child) in map {
                current_path.push(PathSegment::Key(name.clone()));
                collect_unsafe_refs(child, current_path, out);
                current_path.pop();
            }
            current_path.pop();
        }
    }
}

fn pointer_to_segments(pointer: &str) -> Vec<PathSegment> {
    if pointer.is_empty() {
        return Vec::new();
    }
    pointer
        .trim_start_matches('/')
        .split('/')
        .map(|token| {
            let unescaped = token.replace("~1", "/").replace("~0", "~");
            PathSegment::Key(unescaped)
        })
        .collect()
}

fn dfs_find_back_edges(
    root: &Value,
    pointer: &str,
    visiting: &mut HashSet<String>,
    visited: &mut HashSet<String>,
    back_edges: &mut Vec<Vec<PathSegment>>,
) {
    if visited.contains(pointer) {
        return;
    }
    let Some(node) = root.pointer(pointer) else {
        visited.insert(pointer.to_string());
        return;
    };
    visiting.insert(pointer.to_string());

    let mut path = pointer_to_segments(pointer);
    let mut refs = Vec::new();
    collect_unsafe_refs(node, &mut path, &mut refs);

    for (ref_path, target) in refs {
        if visiting.contains(&target) {
            back_edges.push(ref_path);
        } else if !visited.contains(&target) && root.pointer(&target).is_some() {
            dfs_find_back_edges(root, &target, visiting, visited, back_edges);
        }
    }

    visiting.remove(pointer);
    visited.insert(pointer.to_string());
}

fn get_mut_at_path<'a>(mut current: &'a mut Value, path: &[PathSegment]) -> Option<&'a mut Value> {
    for seg in path {
        current = match (current, seg) {
            (Value::Object(map), PathSegment::Key(key)) => map.get_mut(key)?,
            (Value::Array(arr), PathSegment::Index(idx)) => arr.get_mut(*idx)?,
            (Value::Array(arr), PathSegment::Key(key)) => {
                let idx = key.parse::<usize>().ok()?;
                arr.get_mut(idx)?
            }
            _ => return None,
        };
    }
    Some(current)
}

/// Gemini Native `parametersJsonSchema` rejects recursive `$ref` cycles unless
/// the cycle passes through an optional/nullable property or potentially-empty
/// array `items` (HTTP 400: `ref loops are only supported if they include
/// optional or nullable property values, or a potentially-zero-length array
/// items, but a ref loop of required fields was found at ...`).
///
/// Arbitrary-JSON value schemas commonly represent objects as
/// `{"type": "object", "additionalProperties": {"$ref": "#/$defs/__schema0"}}`,
/// which forms an unsupported self-loop through `additionalProperties`.
/// Break only the back-edges of such unsupported cycles so non-cyclic `$ref`s
/// and Gemini-supported recursive shapes remain untouched.
fn break_required_ref_loops(schema: &mut Value) {
    if !contains_any_ref(schema) {
        return;
    }

    let mut defs = BTreeSet::new();
    let mut path = Vec::new();
    collect_definition_pointers(schema, &mut path, &mut defs);

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    let mut back_edges = Vec::new();

    dfs_find_back_edges(schema, "", &mut visiting, &mut visited, &mut back_edges);
    for def_ptr in defs {
        dfs_find_back_edges(
            schema,
            &def_ptr,
            &mut visiting,
            &mut visited,
            &mut back_edges,
        );
    }

    for edge_path in back_edges {
        let is_additional_properties = matches!(
            edge_path.last(),
            Some(PathSegment::Key(key)) if key == "additionalProperties"
        );
        if let Some(target) = get_mut_at_path(schema, &edge_path) {
            if let Some(obj) = target.as_object_mut() {
                let only_ref_and_annotations = obj
                    .keys()
                    .all(|k| matches!(k.as_str(), "$ref" | "description" | "title"));
                if is_additional_properties && only_ref_and_annotations {
                    *target = Value::Bool(true);
                } else {
                    obj.remove("$ref");
                }
            }
        }
    }
}

fn requires_parameters_json_schema(schema: &Value) -> bool {
    match schema {
        Value::Object(obj) => object_requires_parameters_json_schema(obj),
        Value::Array(values) => values.iter().any(requires_parameters_json_schema),
        _ => false,
    }
}

fn object_requires_parameters_json_schema(obj: &Map<String, Value>) -> bool {
    for (key, value) in obj {
        match key.as_str() {
            "type" => {
                if value.is_array() {
                    return true;
                }
            }
            // Gemini `Schema.enum` only takes strings; an integer or boolean
            // enum in `parameters` fails the whole request with
            // `enum[0] (TYPE_STRING)` (#10706), so send it as JSON Schema.
            "enum" => {
                let all_strings = value
                    .as_array()
                    .is_some_and(|values| values.iter().all(Value::is_string));
                if !all_strings {
                    return true;
                }
            }
            "format" | "title" | "description" | "nullable" | "maxItems" | "minItems"
            | "required" | "minProperties" | "maxProperties" | "minLength" | "maxLength"
            | "pattern" | "example" | "propertyOrdering" | "default" | "minimum" | "maximum" => {}
            "properties" => {
                let Some(properties) = value.as_object() else {
                    return true;
                };
                if properties.values().any(requires_parameters_json_schema) {
                    return true;
                }
            }
            "items" => {
                if !value.is_object() || requires_parameters_json_schema(value) {
                    return true;
                }
            }
            "anyOf" => {
                let Some(values) = value.as_array() else {
                    return true;
                };
                if values.iter().any(requires_parameters_json_schema) {
                    return true;
                }
            }
            // JSON Schema keywords that Gemini `parameters` does not accept.
            "$ref"
            | "$defs"
            | "definitions"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "patternProperties"
            | "oneOf"
            | "allOf"
            | "const"
            | "not"
            | "if"
            | "then"
            | "else"
            | "dependentRequired"
            | "dependentSchemas"
            | "contains"
            | "minContains"
            | "maxContains"
            | "prefixItems"
            | "exclusiveMinimum"
            | "exclusiveMaximum"
            | "multipleOf"
            | "examples" => return true,
            // Be conservative for unknown keywords.
            _ => return true,
        }
    }

    false
}

fn to_gemini_schema(schema: Value) -> Value {
    match schema {
        Value::Object(obj) => {
            let mut result = Map::new();

            for (key, value) in obj {
                match key.as_str() {
                    "type" | "format" | "title" | "description" | "nullable" | "enum"
                    | "maxItems" | "minItems" | "required" | "minProperties" | "maxProperties"
                    | "minLength" | "maxLength" | "pattern" | "example" | "propertyOrdering"
                    | "default" | "minimum" | "maximum" => {
                        result.insert(key, value);
                    }
                    "properties" => {
                        if let Some(properties) = value.as_object() {
                            let converted = properties
                                .iter()
                                .map(|(name, property_schema)| {
                                    (name.clone(), to_gemini_schema(property_schema.clone()))
                                })
                                .collect();
                            result.insert("properties".to_string(), Value::Object(converted));
                        }
                    }
                    "items" if value.is_object() => {
                        result.insert("items".to_string(), to_gemini_schema(value));
                    }
                    "anyOf" => {
                        if let Some(values) = value.as_array() {
                            result.insert(
                                "anyOf".to_string(),
                                Value::Array(
                                    values
                                        .iter()
                                        .map(|value| to_gemini_schema(value.clone()))
                                        .collect(),
                                ),
                            );
                        }
                    }
                    _ => {}
                }
            }

            Value::Object(result)
        }
        other => other,
    }
}

pub fn build_gemini_function_declaration(
    name: &str,
    description: Option<&str>,
    input_schema: Value,
) -> Value {
    let mut declaration = Map::new();
    declaration.insert("name".to_string(), json!(name));
    declaration.insert("description".to_string(), json!(description.unwrap_or("")));

    match build_gemini_function_parameters(input_schema) {
        GeminiFunctionParameters::Schema(schema) => {
            declaration.insert("parameters".to_string(), schema);
        }
        GeminiFunctionParameters::JsonSchema(schema) => {
            declaration.insert("parametersJsonSchema".to_string(), schema);
        }
    }

    Value::Object(declaration)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_schema_for_simple_openapi_subset() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "Target city" }
            },
            "required": ["city"]
        });

        let result = build_gemini_function_declaration("weather", Some("Weather lookup"), schema);

        assert!(result.get("parameters").is_some());
        assert!(result.get("parametersJsonSchema").is_none());
        assert_eq!(result["parameters"]["properties"]["city"]["type"], "string");
    }

    #[test]
    fn uses_parameters_json_schema_for_additional_properties() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"],
            "additionalProperties": false
        });

        let result = build_gemini_function_declaration("weather", Some("Weather lookup"), schema);

        assert!(result.get("parameters").is_none());
        assert!(result.get("parametersJsonSchema").is_some());
        assert!(result["parametersJsonSchema"].get("$schema").is_none());
        assert_eq!(
            result["parametersJsonSchema"]["additionalProperties"],
            false
        );
    }

    #[test]
    fn uses_parameters_json_schema_for_one_of() {
        let schema = json!({
            "type": "object",
            "properties": {
                "target": {
                    "oneOf": [
                        { "type": "string" },
                        { "type": "integer" }
                    ]
                }
            }
        });

        let result = build_gemini_function_declaration("search", Some("Search"), schema);

        assert!(result.get("parameters").is_none());
        assert!(result.get("parametersJsonSchema").is_some());
    }

    #[test]
    fn keeps_string_enums_in_parameters() {
        let schema = json!({
            "type": "object",
            "properties": {
                "unit": { "type": "string", "enum": ["c", "f"] }
            }
        });

        let result = build_gemini_function_declaration("weather", None, schema);

        assert!(result.get("parametersJsonSchema").is_none());
        assert_eq!(
            result["parameters"]["properties"]["unit"]["enum"],
            json!(["c", "f"])
        );
    }

    /// #10706: Gemini `Schema.enum` only takes strings, so integer / boolean
    /// enums (top level, nested in `items` or `anyOf`) must go through
    /// `parametersJsonSchema` with their values intact.
    #[test]
    fn uses_parameters_json_schema_for_non_string_enums() {
        for property in [
            json!({ "type": "integer", "enum": [1, 2, 3] }),
            json!({ "type": "boolean", "enum": [true] }),
            json!({ "type": "array", "items": { "type": "number", "enum": [0.5] } }),
            json!({ "anyOf": [{ "type": "integer", "enum": [0] }, { "type": "string" }] }),
        ] {
            let schema = json!({
                "type": "object",
                "properties": { "level": property.clone() }
            });

            let result = build_gemini_function_declaration("t", None, schema);

            assert!(result.get("parameters").is_none(), "{property}");
            assert_eq!(
                result["parametersJsonSchema"]["properties"]["level"], property,
                "{property}"
            );
        }
    }

    /// Regression for P2 (Vertex AI rejecting empty schemas): zero-argument
    /// Anthropic tools (no `input_schema`) must produce `parameters` with an
    /// explicit `type: "object"` and an empty `properties` map so the Gemini
    /// upstream does not return `schema should be of type OBJECT`.
    #[test]
    fn empty_input_schema_produces_explicit_object_type() {
        let result = build_gemini_function_declaration("ping", Some("no-arg"), json!({}));

        assert_eq!(result["parameters"]["type"], "object");
        assert!(result["parameters"]["properties"].is_object());
    }

    /// A schema that carries descriptive fields but no `type` is still a
    /// zero-arg object for Gemini purposes — promote it explicitly.
    #[test]
    fn input_schema_missing_type_is_promoted_to_object() {
        let result = build_gemini_function_declaration(
            "noop",
            None,
            json!({ "description": "does nothing" }),
        );

        assert_eq!(result["parameters"]["type"], "object");
        assert!(result["parameters"]["properties"].is_object());
    }

    /// Defensive: an atomic (non-object) schema is left untouched, because
    /// forcing `type: "object"` here would corrupt primitive parameter types
    /// that happen to flow through this path.
    #[test]
    fn non_object_schema_is_not_mutated() {
        let result = build_gemini_function_declaration("bare", None, json!({ "type": "string" }));

        assert_eq!(result["parameters"]["type"], "string");
        assert!(result["parameters"].get("properties").is_none());
    }

    #[test]
    fn breaks_recursive_json_value_additional_properties_ref_loop() {
        let schema = json!({
            "type": "object",
            "properties": {
                "metadata": { "$ref": "#/$defs/__schema0" }
            },
            "required": ["metadata"],
            "$defs": {
                "__schema0": {
                    "anyOf": [
                        { "type": "null" },
                        { "type": "boolean" },
                        { "type": "integer" },
                        { "type": "number" },
                        { "type": "string" },
                        {
                            "type": "object",
                            "additionalProperties": { "$ref": "#/$defs/__schema0" }
                        },
                        {
                            "type": "array",
                            "items": { "$ref": "#/$defs/__schema0" }
                        }
                    ]
                }
            }
        });

        let result = build_gemini_function_declaration("edit_page", Some("Edit page"), schema);
        let json_schema = result
            .get("parametersJsonSchema")
            .expect("should use parametersJsonSchema");

        assert_eq!(
            json_schema["properties"]["metadata"]["$ref"],
            json!("#/$defs/__schema0")
        );
        assert_eq!(
            json_schema["$defs"]["__schema0"]["anyOf"][5]["additionalProperties"],
            json!(true)
        );
        // Potentially-zero-length array items loop is supported by Gemini and preserved.
        assert_eq!(
            json_schema["$defs"]["__schema0"]["anyOf"][6]["items"]["$ref"],
            json!("#/$defs/__schema0")
        );
    }

    #[test]
    fn breaks_mutual_required_ref_loop_and_preserves_safe_refs() {
        let schema = json!({
            "type": "object",
            "properties": {
                "entry": { "$ref": "#/$defs/A" },
                "safeNode": { "$ref": "#/$defs/Node" }
            },
            "required": ["entry"],
            "$defs": {
                "A": {
                    "type": "object",
                    "properties": {
                        "b": { "$ref": "#/$defs/B" }
                    },
                    "required": ["b"]
                },
                "B": {
                    "type": "object",
                    "properties": {
                        "a": { "$ref": "#/$defs/A", "description": "back link" }
                    },
                    "required": ["a"]
                },
                "Node": {
                    "type": "object",
                    "properties": {
                        "value": { "type": "string" },
                        "next": { "$ref": "#/$defs/Node" },
                        "nullableChild": {
                            "anyOf": [
                                { "$ref": "#/$defs/Node" },
                                { "type": "null" }
                            ]
                        }
                    },
                    "required": ["value", "nullableChild"]
                }
            }
        });

        let result = build_gemini_function_declaration("graph", None, schema);
        let json_schema = &result["parametersJsonSchema"];

        // Required mutual cycle A -> B -> A is broken on the back-edge B.properties.a.
        assert_eq!(
            json_schema["$defs"]["A"]["properties"]["b"]["$ref"],
            json!("#/$defs/B")
        );
        assert!(json_schema["$defs"]["B"]["properties"]["a"]
            .get("$ref")
            .is_none());
        assert_eq!(
            json_schema["$defs"]["B"]["properties"]["a"]["description"],
            json!("back link")
        );

        // Safe recursive refs through optional/nullable properties are preserved.
        assert_eq!(
            json_schema["$defs"]["Node"]["properties"]["next"]["$ref"],
            json!("#/$defs/Node")
        );
        assert_eq!(
            json_schema["$defs"]["Node"]["properties"]["nullableChild"]["anyOf"][0]["$ref"],
            json!("#/$defs/Node")
        );
    }

    #[test]
    fn preserves_non_cyclic_shared_defs() {
        let schema = json!({
            "type": "object",
            "properties": {
                "start": { "$ref": "#/$defs/Point" },
                "end": { "$ref": "#/$defs/Point" }
            },
            "required": ["start", "end"],
            "$defs": {
                "Point": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "number" },
                        "y": { "type": "number" }
                    },
                    "required": ["x", "y"]
                }
            }
        });

        let result = build_gemini_function_declaration("line", None, schema);
        let json_schema = &result["parametersJsonSchema"];
        assert_eq!(
            json_schema["properties"]["start"]["$ref"],
            json!("#/$defs/Point")
        );
        assert_eq!(
            json_schema["properties"]["end"]["$ref"],
            json!("#/$defs/Point")
        );
    }
}
