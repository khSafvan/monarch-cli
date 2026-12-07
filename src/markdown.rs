//! CommonMark + GFM Markdown renderer for Ratatui (`Line<'static>` / `Span<'static>`).

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

pub fn render_markdown(md: &str) -> Vec<Line<'static>> {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TASKLISTS);

    let parser = Parser::new_ext(md, opts);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = Vec::new();
    let mut style_stack: Vec<Style> = vec![Style::default()];

    let mut in_code_block = false;
    let mut in_blockquote = false;
    let mut list_stack: Vec<Option<u64>> = Vec::new();
    let mut link_url: Option<String> = None;

    // Table buffering
    let mut in_table = false;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut cur_row: Vec<String> = Vec::new();
    let mut cur_cell = String::new();
    let mut in_cell = false;

    let flush_line = |lines: &mut Vec<Line<'static>>,
                      cur_spans: &mut Vec<Span<'static>>,
                      in_bq: bool| {
        if cur_spans.is_empty() && !in_bq {
            return;
        }
        let mut out = Vec::new();
        if in_bq {
            out.push(Span::styled("│ ", Style::default().fg(Color::DarkGray)));
        }
        out.append(cur_spans);
        lines.push(Line::from(out));
    };

    for event in parser {
        match event {
            Event::Start(tag) => match tag {
                Tag::Heading { level, .. } => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    let col = match level {
                        HeadingLevel::H1 | HeadingLevel::H2 => Color::LightCyan,
                        _ => Color::Cyan,
                    };
                    style_stack.push(Style::default().fg(col).add_modifier(Modifier::BOLD));
                }
                Tag::Paragraph => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                }
                Tag::BlockQuote(_) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    in_blockquote = true;
                    style_stack.push(Style::default().fg(Color::Gray).add_modifier(Modifier::ITALIC));
                }
                Tag::CodeBlock(kind) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    in_code_block = true;
                    let lang = match kind {
                        CodeBlockKind::Fenced(l) => l.trim().to_string(),
                        CodeBlockKind::Indented => String::new(),
                    };
                    let header = if lang.is_empty() {
                        "───".to_string()
                    } else {
                        format!("─── {lang} ")
                    };
                    lines.push(Line::from(Span::styled(
                        header,
                        Style::default().fg(Color::DarkGray),
                    )));
                    style_stack.push(Style::default().fg(Color::Yellow));
                }
                Tag::List(start) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    list_stack.push(start);
                }
                Tag::Item => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    let indent = "  ".repeat(list_stack.len().saturating_sub(1));
                    let marker = match list_stack.last_mut() {
                        Some(Some(num)) => {
                            let s = format!("{indent}{num}. ");
                            *num += 1;
                            s
                        }
                        _ => format!("{indent}• "),
                    };
                    cur_spans.push(Span::styled(marker, Style::default().fg(Color::Cyan)));
                }
                Tag::Emphasis => {
                    let top = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(top.add_modifier(Modifier::ITALIC));
                }
                Tag::Strong => {
                    let top = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(top.add_modifier(Modifier::BOLD));
                }
                Tag::Strikethrough => {
                    let top = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(top.add_modifier(Modifier::CROSSED_OUT));
                }
                Tag::Link { dest_url, .. } => {
                    link_url = Some(dest_url.to_string());
                    let top = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(top.fg(Color::LightBlue).add_modifier(Modifier::UNDERLINED));
                }
                Tag::Table(_) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    in_table = true;
                    table_rows.clear();
                }
                Tag::TableHead | Tag::TableRow => {
                    cur_row.clear();
                }
                Tag::TableCell => {
                    cur_cell.clear();
                    in_cell = true;
                }
                _ => {}
            },
            Event::End(tag) => match tag {
                TagEnd::Heading(_) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    style_stack.pop();
                }
                TagEnd::Paragraph => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    if list_stack.is_empty() {
                        lines.push(Line::from(""));
                    }
                }
                TagEnd::BlockQuote(_) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    in_blockquote = false;
                    style_stack.pop();
                }
                TagEnd::CodeBlock => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    in_code_block = false;
                    style_stack.pop();
                    lines.push(Line::from(Span::styled(
                        "───",
                        Style::default().fg(Color::DarkGray),
                    )));
                }
                TagEnd::List(_) => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                    list_stack.pop();
                    if list_stack.is_empty() {
                        lines.push(Line::from(""));
                    }
                }
                TagEnd::Item => {
                    flush_line(&mut lines, &mut cur_spans, in_blockquote);
                }
                TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                    style_stack.pop();
                }
                TagEnd::Link => {
                    style_stack.pop();
                    if let Some(url) = link_url.take() {
                        cur_spans.push(Span::styled(
                            format!(" ({url})"),
                            Style::default().fg(Color::DarkGray),
                        ));
                    }
                }
                TagEnd::TableCell => {
                    in_cell = false;
                    cur_row.push(cur_cell.trim().to_string());
                }
                TagEnd::TableHead | TagEnd::TableRow => {
                    if !cur_row.is_empty() {
                        table_rows.push(std::mem::take(&mut cur_row));
                    }
                }
                TagEnd::Table => {
                    in_table = false;
                    render_table(&table_rows, &mut lines);
                    table_rows.clear();
                    lines.push(Line::from(""));
                }
                _ => {}
            },
            Event::Text(txt) => {
                if in_table && in_cell {
                    cur_cell.push_str(&txt);
                    continue;
                }
                let st = *style_stack.last().unwrap_or(&Style::default());
                if in_code_block {
                    for part in txt.split_inclusive('\n') {
                        let clean = part.trim_end_matches('\n');
                        lines.push(Line::from(vec![
                            Span::styled("│ ", Style::default().fg(Color::DarkGray)),
                            Span::styled(clean.to_string(), st),
                        ]));
                    }
                } else {
                    cur_spans.push(Span::styled(txt.to_string(), st));
                }
            }
            Event::Code(code) => {
                if in_table && in_cell {
                    cur_cell.push_str(&code);
                } else {
                    cur_spans.push(Span::styled(
                        code.to_string(),
                        Style::default().fg(Color::Yellow),
                    ));
                }
            }
            Event::SoftBreak => {
                if in_table && in_cell {
                    cur_cell.push(' ');
                } else {
                    cur_spans.push(Span::raw(" "));
                }
            }
            Event::HardBreak => {
                flush_line(&mut lines, &mut cur_spans, in_blockquote);
            }
            Event::Rule => {
                flush_line(&mut lines, &mut cur_spans, in_blockquote);
                lines.push(Line::from(Span::styled(
                    "────────────────────────────────────────",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            Event::TaskListMarker(checked) => {
                let mark = if checked { "[✓] " } else { "[ ] " };
                let col = if checked { Color::LightGreen } else { Color::DarkGray };
                cur_spans.push(Span::styled(mark, Style::default().fg(col)));
            }
            _ => {}
        }
    }

    flush_line(&mut lines, &mut cur_spans, in_blockquote);
    while lines.last().map(|l| l.width() == 0).unwrap_or(false) {
        lines.pop();
    }
    lines
}

fn render_table(rows: &[Vec<String>], out: &mut Vec<Line<'static>>) {
    if rows.is_empty() {
        return;
    }
    let cols = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if cols == 0 {
        return;
    }
    let mut widths = vec![0usize; cols];
    for r in rows {
        for (i, cell) in r.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    for (r_idx, r) in rows.iter().enumerate() {
        let mut spans = Vec::new();
        for (i, w) in widths.iter().enumerate() {
            let val = r.get(i).map(String::as_str).unwrap_or("");
            let pad = " ".repeat(w.saturating_sub(val.chars().count()));
            let st = if r_idx == 0 {
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            spans.push(Span::styled(format!("{val}{pad}"), st));
            if i + 1 < cols {
                spans.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
            }
        }
        out.push(Line::from(spans));
        if r_idx == 0 {
            let sep: Vec<String> = widths.iter().map(|w| "─".repeat(*w)).collect();
            out.push(Line::from(Span::styled(
                sep.join("─┼─"),
                Style::default().fg(Color::DarkGray),
            )));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_headings_lists_code_and_tables() {
        let md = "# Title\n\n- **item** with `code`\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\n```rust\nlet x = 1;\n```";
        let lines = render_markdown(md);
        let text: String = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(text.contains("Title"));
        assert!(text.contains("• item with code"));
        assert!(text.contains("1 │ 2"));
        assert!(text.contains("│ let x = 1;"));
    }
}
