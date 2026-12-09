//! A small, dependency-free WGSL source-templating layer.
//!
//! Every compute kernel in this crate is authored as a template containing
//! `{{name}}` placeholders. Rendering substitutes named fragments, which lets
//! the processor layer:
//!
//! - adjust compile-time parameters such as the workgroup size or the
//!   transform length,
//! - splice in helper definitions before the kernel (for example a fused
//!   input reader that applies a window), and
//! - prepend or append code inside the kernel body (for example a fused
//!   normalization or an instrumentation preamble).
//!
//! The renderer is deliberately minimal: it performs no WGSL parsing and
//! imposes no policy on what a fragment may contain. That keeps the low-level
//! layer open for experiments while the processor layer uses it in a
//! controlled way.
//!
//! # Example
//!
//! ```
//! use wgpu_sdr::template::{ShaderTemplate, TemplateValues};
//!
//! const KERNEL: ShaderTemplate = ShaderTemplate::new(
//!     "double",
//!     r#"
//!     @compute @workgroup_size({{wg}}, 1, 1)
//!     fn main(@builtin(global_invocation_id) id: vec3<u32>) {
//!         {{prologue}}
//!         data[id.x] = data[id.x] * 2.0;
//!     }
//!     "#,
//! );
//!
//! let mut values = TemplateValues::new();
//! values.set("wg", "64").set("prologue", "// fused instrumentation");
//! let source = KERNEL.render(&values).unwrap();
//! assert!(source.contains("@workgroup_size(64, 1, 1)"));
//! ```

use std::collections::BTreeMap;
use std::fmt;

/// A WGSL source template with `{{name}}` placeholders.
///
/// Templates are borrowed from `'static` strings so that kernel sources can be
/// declared as constants. Use [`render_named`] to render dynamically built
/// sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderTemplate {
    name: &'static str,
    source: &'static str,
}

impl ShaderTemplate {
    /// Create a template from a name (used in error messages) and its source.
    pub const fn new(name: &'static str, source: &'static str) -> Self {
        Self { name, source }
    }

    /// The template's diagnostic name.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The raw template source, including placeholders.
    pub const fn source(&self) -> &'static str {
        self.source
    }

    /// Render the template, replacing each `{{name}}` with its value.
    ///
    /// Placeholder names are trimmed, so `{{ workgroup_size }}` and
    /// `{{workgroup_size}}` are equivalent. Values that are provided but not
    /// referenced are ignored.
    pub fn render(&self, values: &TemplateValues) -> Result<String, TemplateError> {
        render_named(self.name, self.source, values)
    }

    /// List the distinct placeholder names used by the template, in source
    /// order. Useful for diagnostics and tests.
    pub fn placeholders(&self) -> Vec<&'static str> {
        placeholders(self.source)
    }
}

/// A set of substitution values for [`ShaderTemplate::render`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TemplateValues {
    values: BTreeMap<String, String>,
}

impl TemplateValues {
    /// Create an empty value set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a value and return `self` for chaining.
    pub fn set(&mut self, name: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.values.insert(name.into(), value.into());
        self
    }

    /// Builder-style variant of [`Self::set`].
    #[must_use]
    pub fn with(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.set(name, value);
        self
    }

    /// Look up a value.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    /// Iterate over the values in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.values
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
    }

    /// Number of values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl FromIterator<(String, String)> for TemplateValues {
    fn from_iter<T: IntoIterator<Item = (String, String)>>(iter: T) -> Self {
        Self {
            values: iter.into_iter().collect(),
        }
    }
}

/// Render a dynamically built template source.
///
/// `name` is only used for diagnostics.
pub fn render_named(
    name: &'static str,
    source: &str,
    values: &TemplateValues,
) -> Result<String, TemplateError> {
    let mut output = String::with_capacity(source.len());
    let mut rest = source;
    let mut base = 0usize;

    while let Some(open) = rest.find("{{") {
        let at = base + open;
        output.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("}}") else {
            return Err(TemplateError {
                template: name,
                kind: TemplateErrorKind::UnclosedPlaceholder { at },
            });
        };
        let placeholder = after_open[..close].trim();
        if placeholder.is_empty() {
            return Err(TemplateError {
                template: name,
                kind: TemplateErrorKind::EmptyPlaceholder { at },
            });
        }
        let Some(value) = values.get(placeholder) else {
            return Err(TemplateError {
                template: name,
                kind: TemplateErrorKind::MissingValue {
                    placeholder: placeholder.to_owned(),
                    at,
                },
            });
        };
        output.push_str(value);
        base = at + 2 + close + 2;
        rest = &after_open[close + 2..];
    }

    output.push_str(rest);
    Ok(output)
}

/// List the distinct placeholder names in a `'static` source, in source order.
pub fn placeholders(source: &'static str) -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    let mut rest = source;
    while let Some(open) = rest.find("{{") {
        let after_open: &'static str = &rest[open + 2..];
        let Some(close) = after_open.find("}}") else {
            break;
        };
        let name = after_open[..close].trim();
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
        rest = &after_open[close + 2..];
    }
    names
}

/// Why a template could not be rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateErrorKind {
    /// A `{{` had no matching `}}`.
    UnclosedPlaceholder {
        /// Byte offset of the `{{`.
        at: usize,
    },
    /// A placeholder was written as `{{}}` or `{{   }}`.
    EmptyPlaceholder {
        /// Byte offset of the `{{`.
        at: usize,
    },
    /// No value was supplied for a referenced placeholder.
    MissingValue {
        /// The referenced name.
        placeholder: String,
        /// Byte offset of the `{{`.
        at: usize,
    },
}

/// An error returned by [`ShaderTemplate::render`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateError {
    template: &'static str,
    kind: TemplateErrorKind,
}

impl TemplateError {
    /// The name of the template that failed.
    pub fn template(&self) -> &'static str {
        self.template
    }

    /// The specific failure.
    pub fn kind(&self) -> &TemplateErrorKind {
        &self.kind
    }
}

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            TemplateErrorKind::UnclosedPlaceholder { at } => write!(
                f,
                "template `{}`: unclosed placeholder starting at byte {at}",
                self.template
            ),
            TemplateErrorKind::EmptyPlaceholder { at } => {
                write!(
                    f,
                    "template `{}`: empty placeholder at byte {at}",
                    self.template
                )
            }
            TemplateErrorKind::MissingValue { placeholder, at } => write!(
                f,
                "template `{}`: no value for placeholder `{placeholder}` at byte {at}",
                self.template
            ),
        }
    }
}

impl std::error::Error for TemplateError {}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: ShaderTemplate = ShaderTemplate::new(
        "test",
        "a {{ x }} b {{y}} c",
    );

    #[test]
    fn substitutes_and_trims() {
        let values = TemplateValues::new().with("x", "1").with("y", "two");
        assert_eq!(TEMPLATE.render(&values).unwrap(), "a 1 b two c");
    }

    #[test]
    fn missing_value_is_an_error() {
        let values = TemplateValues::new().with("x", "1");
        let err = TEMPLATE.render(&values).unwrap_err();
        assert_eq!(
            err.kind(),
            &TemplateErrorKind::MissingValue {
                placeholder: "y".to_owned(),
                at: 12
            }
        );
    }

    #[test]
    fn unclosed_placeholder_is_an_error() {
        let template = ShaderTemplate::new("unclosed", "x {{ y");
        let err = template.render(&TemplateValues::new()).unwrap_err();
        assert!(matches!(
            err.kind(),
            TemplateErrorKind::UnclosedPlaceholder { .. }
        ));
    }

    #[test]
    fn empty_placeholder_is_an_error() {
        let template = ShaderTemplate::new("empty", "x {{  }} y");
        let err = template.render(&TemplateValues::new()).unwrap_err();
        assert!(matches!(
            err.kind(),
            TemplateErrorKind::EmptyPlaceholder { .. }
        ));
    }

    #[test]
    fn extra_values_are_ignored() {
        let values = TemplateValues::new()
            .with("x", "1")
            .with("y", "2")
            .with("unused", "3");
        assert_eq!(TEMPLATE.render(&values).unwrap(), "a 1 b 2 c");
    }

    #[test]
    fn placeholders_are_listed_once_in_order() {
        assert_eq!(TEMPLATE.placeholders(), vec!["x", "y"]);
    }

    #[test]
    fn fragments_can_contain_placeholder_like_text() {
        let values = TemplateValues::new()
            .with("x", "{{not_a_placeholder}}")
            .with("y", "2");
        // Substituted text is inserted verbatim and not rescanned.
        assert_eq!(
            TEMPLATE.render(&values).unwrap(),
            "a {{not_a_placeholder}} b 2 c"
        );
    }
}
