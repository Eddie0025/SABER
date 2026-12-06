/**
 * Markdown Parser with Code Block Syntax Highlighting, KaTeX Math, & Tables
 */

const MarkdownRenderer = {
  escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  },

  renderMath(expr, displayMode) {
    const clean = expr.trim();
    if (window.katex) {
      try {
        return window.katex.renderToString(clean, {
          displayMode,
          throwOnError: false,
          strict: false,
        });
      } catch (e) {
        // fallback below
      }
    }
    return displayMode
      ? `<pre class="math-fallback">${this.escapeHtml(clean)}</pre>`
      : `<code>${this.escapeHtml(clean)}</code>`;
  },

  render(markdown) {
    if (!markdown) return "";

    let text = markdown;
    const placeholders = [];
    const stash = (html) => {
      const token = `@@SABER_BLOCK_${placeholders.length}@@`;
      placeholders.push(html);
      return token;
    };

    // 1. Stash fenced code blocks so inner *, $, # are never mangled
    text = text.replace(/```([a-zA-Z0-9_-]+)?\n([\s\S]*?)```/g, (match, lang, code) => {
      const language = (lang || "text").toLowerCase();
      const codeId = "code_" + Math.random().toString(36).substring(2, 9);

      let highlightedCode = this.escapeHtml(code.trim());
      if (window.hljs && window.hljs.getLanguage(language)) {
        try {
          highlightedCode = window.hljs.highlight(code.trim(), { language }).value;
        } catch (e) {}
      }

      return stash(`
        <div class="code-block-wrapper">
          <div class="code-block-header">
            <span>${this.escapeHtml(language)}</span>
            <button class="copy-code-btn" onclick="MarkdownRenderer.copyCode('${codeId}')">
              <svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
              </svg>
              <span>Copy</span>
            </button>
          </div>
          <pre><code id="${codeId}" class="hljs language-${this.escapeHtml(language)}">${highlightedCode}</code></pre>
        </div>
      `);
    });

    // 2. Stash inline code
    text = text.replace(/`([^`]+)`/g, (match, code) => {
      return stash(`<code>${this.escapeHtml(code)}</code>`);
    });

    // 3. Stash display math ($$...$$ and \[...\])
    text = text.replace(/\$\$([\s\S]*?)\$\$/g, (m, expr) => {
      return stash(`<div class="math-display">${this.renderMath(expr, true)}</div>`);
    });
    text = text.replace(/\\\[([\s\S]*?)\\\]/g, (m, expr) => {
      return stash(`<div class="math-display">${this.renderMath(expr, true)}</div>`);
    });

    // 4. Stash inline math ($...$ and \(...\)), avoiding currency like $14.37M
    text = text.replace(/\\\(([\s\S]*?)\\\)/g, (m, expr) => {
      return stash(this.renderMath(expr, false));
    });
    text = text.replace(/\$([^\n$]+?)\$/g, (m, expr) => {
      const trimmed = expr.trim();
      // Skip currency like $14.37M or $100
      if (/^\d[\d,.\s]*[KMBT]?$/i.test(trimmed)) {
        return m;
      }
      return stash(this.renderMath(trimmed, false));
    });

    // 5. Headers
    text = text.replace(/^#### (.*$)/gim, "<h4>$1</h4>");
    text = text.replace(/^### (.*$)/gim, "<h3>$1</h3>");
    text = text.replace(/^## (.*$)/gim, "<h2>$1</h2>");
    text = text.replace(/^# (.*$)/gim, "<h1>$1</h1>");

    // 6. Blockquotes
    text = text.replace(/^>\s+(.*)$/gim, "<blockquote>$1</blockquote>");

    // 7. Bold & Italic
    text = text.replace(/\*\*\*(.*?)\*\*\*/g, "<strong><em>$1</em></strong>");
    text = text.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/\*(.*?)\*/g, "<em>$1</em>");

    // 8. Lists
    text = text.replace(/^\s*[-*]\s+(.*)$/gim, "<li>$1</li>");
    text = text.replace(/(<li>.*<\/li>)/gim, "<ul>$1</ul>");
    text = text.replace(/<\/ul>\s*<ul>/gim, "");

    text = text.replace(/^\s*\d+\.\s+(.*)$/gim, "<ol-item>$1</ol-item>");
    text = text.replace(/(<ol-item>.*<\/ol-item>)/gim, "<ol>$1</ol>");
    text = text.replace(/<ol-item>/gim, "<li>").replace(/<\/ol-item>/gim, "</li>");
    text = text.replace(/<\/ol>\s*<ol>/gim, "");

    // 9. Paragraphs & Tables
    const blocks = text.split(/\n\n+/);
    text = blocks
      .map(b => {
        b = b.trim();
        if (!b) return "";
        if (
          b.startsWith("<h1>") ||
          b.startsWith("<h2>") ||
          b.startsWith("<h3>") ||
          b.startsWith("<h4>") ||
          b.startsWith("<ul>") ||
          b.startsWith("<ol>") ||
          b.startsWith("<blockquote>") ||
          b.startsWith("@@SABER_BLOCK_")
        ) {
          return b;
        }
        // Simple GFM table support
        const lines = b.split("\n");
        if (lines.length >= 2 && lines[0].includes("|") && /^\|?[\s:-]+\|/.test(lines[1])) {
          const parseRow = (row) =>
            row.replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
          const headers = parseRow(lines[0]);
          const bodyRows = lines.slice(2).map(parseRow);
          let tableHtml = `<table class="md-table"><thead><tr>${headers.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>`;
          bodyRows.forEach(r => {
            tableHtml += `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`;
          });
          tableHtml += "</tbody></table>";
          return tableHtml;
        }
        return `<p>${b.replace(/\n/g, "<br>")}</p>`;
      })
      .join("\n");

    // 10. Restore stashed blocks
    placeholders.forEach((html, idx) => {
      text = text.replace(`@@SABER_BLOCK_${idx}@@`, html);
    });

    return text;
  },

  copyCode(codeId) {
    const codeEl = document.getElementById(codeId);
    if (!codeEl) return;
    const textToCopy = codeEl.innerText || codeEl.textContent;
    navigator.clipboard.writeText(textToCopy).then(() => {
      const btn = codeEl.closest(".code-block-wrapper").querySelector(".copy-code-btn span");
      if (btn) {
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => {
          btn.textContent = orig;
        }, 2000);
      }
    });
  }
};
