use anyhow::{Context, Result, bail, ensure};
use std::{fs, path::PathBuf};
use yaml_serde::{Mapping, Value};

pub(super) struct Article {
    pub headline: String,
    pub body: String,
}

pub(super) fn read(paths: &[PathBuf]) -> Result<Article> {
    let [path] = paths else {
        bail!("Choose one Markdown file at a time.");
    };
    ensure!(
        path.extension().is_some_and(|ext| {
            ["md", "markdown", "mdx"]
                .iter()
                .any(|suffix| ext.eq_ignore_ascii_case(suffix))
        }),
        "Choose a Markdown file (.md, .markdown or .mdx)."
    );
    let text =
        fs::read_to_string(path).with_context(|| format!("Could not read {}", path.display()))?;
    parse(&text)
}

fn parse(text: &str) -> Result<Article> {
    let (_, rest) = text
        .strip_prefix('\u{feff}')
        .unwrap_or(text)
        .split_once('\n')
        .filter(|(line, _)| line.trim_end() == "---")
        .context("Start the Markdown file with YAML frontmatter between --- lines.")?;

    // Keep the original line endings and whitespace after the closing fence.
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end() == "---" {
            let metadata: Mapping =
                yaml_serde::from_str(&rest[..offset]).context("Invalid YAML frontmatter")?;
            let title = metadata
                .get("title")
                .and_then(Value::as_str)
                .filter(|title| !title.trim().is_empty())
                .context("Add a nonempty title to the Markdown frontmatter.")?;
            return Ok(Article {
                headline: title.to_owned(),
                body: rest[offset + line.len()..].to_owned(),
            });
        }
        offset += line.len();
    }
    bail!("Close the Markdown frontmatter with --- on its own line.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_top_level_title_and_preserves_markdown() -> Result<()> {
        let body = "\n# Introduction\n\n    code\n---\n**More**  \n";
        let article = parse(&format!(
            "---\nauthor:\n  title: Editor\ntitle: \"Café: #1 ✈\" # comment\ntags: [one, two]\n---\n{body}"
        ))?;
        assert_eq!(article.headline, "Café: #1 ✈");
        assert_eq!(article.body, body);
        Ok(())
    }

    #[test]
    fn accepts_bom_crlf_and_folded_titles() -> Result<()> {
        let article = parse("\u{feff}---\r\ntitle: >-\r\n  A long\r\n  title\r\n---\r\nPost\r\n")?;
        assert_eq!(article.headline, "A long title");
        assert_eq!(article.body, "Post\r\n");
        Ok(())
    }

    #[test]
    fn rejects_incomplete_frontmatter_or_invalid_titles() {
        for text in [
            "Plain text\n---\ntitle: Too late\n---",
            "---\ntitle: Unclosed\n",
            "---\ntitle: [broken\n---\nBody",
            "---\nauthor:\n  title: Nested\n---",
            "---\ntitle: '  '\n---",
            "---\ntitle: [one, two]\n---",
        ] {
            assert!(parse(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn reads_one_markdown_file_and_allows_an_empty_body() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("My post.MD");
        fs::write(&path, "---\ntitle: 'A writer''s desk'\n---")?;
        let article = read(std::slice::from_ref(&path))?;
        assert_eq!(article.headline, "A writer's desk");
        assert_eq!(article.body, "");
        let other = dir.path().join("other.txt");
        fs::copy(&path, &other)?;
        assert!(read(&[other]).is_err());
        assert!(read(&[path.clone(), path]).is_err());
        Ok(())
    }
}
