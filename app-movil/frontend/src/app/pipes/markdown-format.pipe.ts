import { Pipe, PipeTransform } from '@angular/core';
import { DomSanitizer, SafeHtml } from '@angular/platform-browser';

@Pipe({
  name: 'markdownFormat',
  standalone: true,
})
export class MarkdownFormatPipe implements PipeTransform {
  constructor(private sanitizer: DomSanitizer) {}

  private escapeHtml(raw: string): string {
    return raw
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  private formatInline(escaped: string): string {
    return escaped
      .replace(/`([^`\n]+)`/g, '<code>$1</code>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^\*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  }

  transform(value: string): SafeHtml {
    if (!value) return '';

    const escaped = this.escapeHtml(String(value));
    const lines = escaped.split(/\r?\n/);
    const out: string[] = [];
    let inList = false;

    const closeList = () => {
      if (inList) {
        out.push('</ul>');
        inList = false;
      }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeList();
        out.push('<div class="sp-md-spacer"></div>');
        continue;
      }

      if (trimmed.startsWith('&gt; ')) {
        closeList();
        out.push(`<blockquote class="sp-md-quote">${this.formatInline(trimmed.slice(5))}</blockquote>`);
        continue;
      }

      const hMatch = trimmed.match(/^#{1,4}\s+(.+)$/);
      if (hMatch) {
        closeList();
        out.push(`<div class="sp-md-heading">${this.formatInline(hMatch[1])}</div>`);
        continue;
      }

      const liMatch = trimmed.match(/^[-•]\s+(.+)$/);
      if (liMatch) {
        if (!inList) {
          out.push('<ul class="sp-md-list">');
          inList = true;
        }
        out.push(`<li>${this.formatInline(liMatch[1])}</li>`);
        continue;
      }

      closeList();
      out.push(`<div class="sp-md-line">${this.formatInline(line)}</div>`);
    }
    closeList();

    return this.sanitizer.bypassSecurityTrustHtml(out.join(''));
  }
}
