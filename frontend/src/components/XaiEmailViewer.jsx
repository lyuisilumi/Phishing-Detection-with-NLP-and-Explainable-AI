import React, { memo, useState, useMemo } from 'react';
import { Eye, Info } from 'lucide-react';

export const CATEGORY_STYLES = {
  urgency: {
    badge: 'bg-amber-950/50 text-amber-300 border-amber-500/40',
    mark: 'bg-amber-500/20 text-amber-100 border-b border-amber-400 hover:bg-amber-500/35',
    dot: 'bg-amber-400',
    bar: 'bg-amber-400',
    title: 'Urgência / Pressão Temporal',
  },
  fear: {
    badge: 'bg-rose-950/50 text-rose-300 border-rose-500/40',
    mark: 'bg-rose-500/25 text-rose-100 border-b border-rose-400 hover:bg-rose-500/40',
    dot: 'bg-rose-400',
    bar: 'bg-rose-500',
    title: 'Medo / Coerção / Ameaça',
  },
  authority: {
    badge: 'bg-purple-950/50 text-purple-300 border-purple-500/40',
    mark: 'bg-purple-500/20 text-purple-100 border-b border-purple-400 hover:bg-purple-500/35',
    dot: 'bg-purple-400',
    bar: 'bg-purple-400',
    title: 'Autoridade / Impersonação',
  },
  action: {
    badge: 'bg-orange-950/50 text-orange-300 border-orange-500/40',
    mark: 'bg-orange-500/20 text-orange-100 border-b border-orange-400 hover:bg-orange-500/35',
    dot: 'bg-orange-400',
    bar: 'bg-orange-400',
    title: 'Indução à Ação (Clique)',
  },
  reward: {
    badge: 'bg-emerald-950/50 text-emerald-300 border-emerald-500/40',
    mark: 'bg-emerald-500/20 text-emerald-100 border-b border-emerald-400 hover:bg-emerald-500/35',
    dot: 'bg-emerald-400',
    bar: 'bg-emerald-400',
    title: 'Recompensa / Isca Financeira',
  },
  sensitive: {
    badge: 'bg-red-950/50 text-red-300 border-red-500/40',
    mark: 'bg-red-500/25 text-red-100 border-b border-red-400 hover:bg-red-500/40',
    dot: 'bg-red-400',
    bar: 'bg-red-500',
    title: 'Coleta de Dados Sensíveis',
  },
  suspicious_url: {
    badge: 'bg-fuchsia-950/50 text-fuchsia-300 border-fuchsia-500/40',
    mark: 'bg-fuchsia-500/20 text-fuchsia-100 border-b border-fuchsia-400 hover:bg-fuchsia-500/35 font-mono text-[13px]',
    dot: 'bg-fuchsia-400',
    bar: 'bg-fuchsia-400',
    title: 'URL / Domínio Suspeito',
  },
  transformer_attention: {
    badge: 'bg-sky-950/50 text-sky-300 border-sky-500/40',
    mark: 'bg-sky-500/20 text-sky-100 border-b border-sky-400 hover:bg-sky-500/35',
    dot: 'bg-sky-400',
    bar: 'bg-sky-400',
    title: 'Saliência Neural (Input×Grad)',
  },
};

function XaiEmailViewer({ body, highlights = [], verdict }) {
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [activeHighlight, setActiveHighlight] = useState(null);

  const visibleHighlights = useMemo(() => {
    if (selectedCategory === 'all') return highlights;
    return highlights.filter((h) => h.category === selectedCategory);
  }, [highlights, selectedCategory]);

  const segments = useMemo(() => {
    if (!body) return [];
    if (!visibleHighlights || visibleHighlights.length === 0) {
      return [{ type: 'plain', text: body, key: 'plain-0' }];
    }

    const sorted = [...visibleHighlights].sort((a, b) => a.start - b.start);
    const resultSegments = [];
    let cursor = 0;

    sorted.forEach((hl, idx) => {
      const start = Math.max(cursor, hl.start);
      const end = Math.min(body.length, hl.end);
      if (start > cursor) {
        resultSegments.push({
          type: 'plain',
          text: body.slice(cursor, start),
          key: `plain-${idx}-${cursor}`,
        });
      }
      if (end > start) {
        resultSegments.push({
          type: 'highlight',
          text: body.slice(start, end),
          meta: hl,
          key: `hl-${idx}-${start}`,
        });
        cursor = end;
      }
    });

    if (cursor < body.length) {
      resultSegments.push({
        type: 'plain',
        text: body.slice(cursor),
        key: `plain-end-${cursor}`,
      });
    }

    return resultSegments;
  }, [body, visibleHighlights]);

  const categoryCounts = useMemo(
    () =>
      highlights.reduce((acc, h) => {
        acc[h.category] = (acc[h.category] || 0) + 1;
        return acc;
      }, {}),
    [highlights]
  );

  return (
    <div className="rounded-lg bg-[#131823] border border-[#242c3d] overflow-hidden">
      {/* Cabeçalho da Visualização XAI */}
      <div className="px-4 py-3 border-b border-[#242c3d] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Eye className="w-4 h-4 text-slate-400" />
          <h3 className="text-[11px] font-medium uppercase tracking-wider text-slate-300">
            XAI Visual — Evidências no Corpo do E-mail
          </h3>
        </div>
        <span className="text-xs font-mono text-slate-400">
          {highlights.length}{' '}
          {highlights.length === 1 ? 'evidência' : 'evidências'}
        </span>
      </div>

      {/* Filtro de Categorias */}
      {highlights.length > 0 && (
        <div className="px-4 py-2.5 bg-[#0f141e]/60 border-b border-[#242c3d] flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSelectedCategory('all')}
            className={`px-2 py-1 rounded-md text-xs font-medium border transition-colors ${
              selectedCategory === 'all'
                ? 'bg-[#1a2232] border-[#334057] text-slate-100'
                : 'bg-[#131823] border-[#242c3d] text-slate-400 hover:text-slate-200 hover:border-[#334057]'
            }`}
          >
            Todos ({highlights.length})
          </button>

          {Object.entries(categoryCounts).map(([cat, count]) => {
            const style = CATEGORY_STYLES[cat] || CATEGORY_STYLES.transformer_attention;
            const isSelected = selectedCategory === cat;
            return (
              <button
                key={cat}
                type="button"
                onClick={() => setSelectedCategory(isSelected ? 'all' : cat)}
                className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-xs font-medium border transition-colors ${
                  isSelected
                    ? style.badge
                    : 'bg-[#131823] border-[#242c3d] text-slate-300 hover:bg-[#1a2232] hover:border-[#334057]'
                }`}
              >
                <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
                <span>{style.title}</span>
                <span className="font-mono opacity-75">({count})</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Corpo do E-mail Renderizado com Highlights Interativos */}
      <div className="p-4 bg-[#0f141e] text-sm leading-7 text-slate-200 whitespace-pre-wrap font-sans selection:bg-blue-500/30">
        {segments.map((seg) => {
          if (seg.type === 'plain') {
            return <span key={seg.key}>{seg.text}</span>;
          }
          const hl = seg.meta;
          const style = CATEGORY_STYLES[hl.category] || CATEGORY_STYLES.transformer_attention;
          const isSelected = activeHighlight && activeHighlight.start === hl.start;

          return (
            <mark
              key={seg.key}
              onClick={() => setActiveHighlight(hl)}
              onMouseEnter={() => setActiveHighlight(hl)}
              className={`px-1 py-0.5 mx-0.5 rounded-sm cursor-pointer transition-colors inline ${style.mark} ${
                isSelected ? 'ring-1 ring-slate-200/80' : ''
              }`}
              title={`${hl.label} (Peso: ${Math.round(hl.weight * 100)}%) — ${hl.reason}`}
            >
              {seg.text}
            </mark>
          );
        })}
      </div>

      {/* Painel de Inspeção com altura mínima fixa para evitar layout shift */}
      <div className="px-4 py-3 bg-[#131823] border-t border-[#242c3d] min-h-[88px] flex items-center">
        {activeHighlight ? (
          <div className="w-full flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-1 min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded border ${
                    (
                      CATEGORY_STYLES[activeHighlight.category] ||
                      CATEGORY_STYLES.transformer_attention
                    ).badge
                  }`}
                >
                  {activeHighlight.label}
                </span>
                <span className="text-xs font-mono font-medium text-slate-100 bg-[#0f141e] border border-[#242c3d] px-2 py-0.5 rounded truncate max-w-[240px]">
                  &ldquo;{activeHighlight.text}&rdquo;
                </span>
                {activeHighlight.mitre && (
                  <span className="text-[11px] font-mono text-slate-400">
                    {activeHighlight.mitre}
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                {activeHighlight.reason}
              </p>
            </div>

            <div className="flex items-center gap-4 shrink-0 sm:text-right">
              <div>
                <span className="block text-[10px] uppercase tracking-wider text-slate-400">
                  Impacto XAI
                </span>
                <span className="text-sm font-semibold font-mono tabular-nums text-slate-100">
                  {Math.round(activeHighlight.weight * 100)}%
                </span>
              </div>
              {activeHighlight.transformer_saliency !== undefined &&
                activeHighlight.transformer_saliency !== null && (
                  <div>
                    <span className="block text-[10px] uppercase tracking-wider text-slate-400">
                      Saliência Grad.
                    </span>
                    <span className="text-sm font-semibold font-mono tabular-nums text-sky-400">
                      {(activeHighlight.transformer_saliency * 100).toFixed(0)}%
                    </span>
                  </div>
                )}
            </div>
          </div>
        ) : (
          <div className="w-full flex items-center gap-2 text-xs text-slate-400">
            <Info className="w-4 h-4 text-slate-500 shrink-0" />
            <span>
              {highlights.length > 0
                ? 'Passe o mouse ou clique sobre qualquer trecho destacado acima para inspecionar a justificativa XAI e o mapeamento MITRE ATT&CK.'
                : verdict === 'Legítimo'
                ? 'Nenhum gatilho de manipulação psicológica, link suspeito ou termo de coerção foi detectado neste e-mail.'
                : 'Análise concluída pelo modelo de IA.'}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

export default memo(XaiEmailViewer);
