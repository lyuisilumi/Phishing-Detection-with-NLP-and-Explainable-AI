import React, { useState } from 'react';
import { Eye, Sparkles, Info, ShieldAlert } from 'lucide-react';

export const CATEGORY_STYLES = {
  urgency: {
    badge: 'bg-amber-500/20 text-amber-200 border-amber-500/40',
    mark: 'bg-amber-500/25 text-amber-100 border-b-2 border-amber-400 hover:bg-amber-500/40',
    dot: 'bg-amber-400',
    bar: 'bg-amber-400',
    title: 'Urgência / Pressão Temporal',
  },
  fear: {
    badge: 'bg-rose-500/20 text-rose-200 border-rose-500/40',
    mark: 'bg-rose-500/30 text-rose-100 border-b-2 border-rose-400 hover:bg-rose-500/45',
    dot: 'bg-rose-400',
    bar: 'bg-rose-500',
    title: 'Medo / Coerção / Ameaça',
  },
  authority: {
    badge: 'bg-purple-500/20 text-purple-200 border-purple-500/40',
    mark: 'bg-purple-500/25 text-purple-100 border-b-2 border-purple-400 hover:bg-purple-500/40',
    dot: 'bg-purple-400',
    bar: 'bg-purple-400',
    title: 'Autoridade / Impersonação',
  },
  action: {
    badge: 'bg-orange-500/20 text-orange-200 border-orange-500/40',
    mark: 'bg-orange-500/25 text-orange-100 border-b-2 border-orange-400 hover:bg-orange-500/40',
    dot: 'bg-orange-400',
    bar: 'bg-orange-400',
    title: 'Indução à Ação (Clique)',
  },
  reward: {
    badge: 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40',
    mark: 'bg-emerald-500/25 text-emerald-100 border-b-2 border-emerald-400 hover:bg-emerald-500/40',
    dot: 'bg-emerald-400',
    bar: 'bg-emerald-400',
    title: 'Recompensa / Isca Financeira',
  },
  sensitive: {
    badge: 'bg-red-600/25 text-red-200 border-red-500/50',
    mark: 'bg-red-600/35 text-red-100 border-b-2 border-red-400 hover:bg-red-600/50',
    dot: 'bg-red-400',
    bar: 'bg-red-500',
    title: 'Coleta de Dados Sensíveis',
  },
  suspicious_url: {
    badge: 'bg-fuchsia-500/20 text-fuchsia-200 border-fuchsia-500/40',
    mark: 'bg-fuchsia-500/30 text-fuchsia-100 border-b-2 border-fuchsia-400 hover:bg-fuchsia-500/45 font-mono text-[13px]',
    dot: 'bg-fuchsia-400',
    bar: 'bg-fuchsia-400',
    title: 'URL / Domínio Suspeito',
  },
  transformer_attention: {
    badge: 'bg-sky-500/20 text-sky-200 border-sky-500/40',
    mark: 'bg-sky-500/25 text-sky-100 border-b-2 border-sky-400 hover:bg-sky-500/40',
    dot: 'bg-sky-400',
    bar: 'bg-sky-400',
    title: 'Atenção Semântica (Transformer)',
  },
};

export default function XaiEmailViewer({ body, highlights = [], verdict }) {
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [activeHighlight, setActiveHighlight] = useState(null);

  // Filtra highlights se o usuário clicar em uma categoria específica da legenda
  const visibleHighlights =
    selectedCategory === 'all'
      ? highlights
      : highlights.filter((h) => h.category === selectedCategory);

  // Constrói os segmentos do texto intercalando texto normal e spans destacados
  const buildSegments = () => {
    if (!body) return [];
    if (!visibleHighlights || visibleHighlights.length === 0) {
      return [{ type: 'plain', text: body, key: 'plain-0' }];
    }

    const sorted = [...visibleHighlights].sort((a, b) => a.start - b.start);
    const segments = [];
    let cursor = 0;

    sorted.forEach((hl, idx) => {
      const start = Math.max(cursor, hl.start);
      const end = Math.min(body.length, hl.end);
      if (start > cursor) {
        segments.push({
          type: 'plain',
          text: body.slice(cursor, start),
          key: `plain-${idx}-${cursor}`,
        });
      }
      if (end > start) {
        segments.push({
          type: 'highlight',
          text: body.slice(start, end),
          meta: hl,
          key: `hl-${idx}-${start}`,
        });
        cursor = end;
      }
    });

    if (cursor < body.length) {
      segments.push({
        type: 'plain',
        text: body.slice(cursor),
        key: `plain-end-${cursor}`,
      });
    }

    return segments;
  };

  const segments = buildSegments();

  // Contagem de categorias presentes nos highlights
  const categoryCounts = highlights.reduce((acc, h) => {
    acc[h.category] = (acc[h.category] || 0) + 1;
    return acc;
  }, {});

  return (
    <div className="rounded-xl bg-slate-950/80 border border-slate-800 overflow-hidden">
      {/* Cabeçalho da Visualização XAI */}
      <div className="px-4 py-3 bg-slate-900/80 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Eye className="w-4 h-4 text-indigo-400" />
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
            Explainable AI (XAI) — Mapeamento de Gatilhos e Atenção no Corpo do E-mail
          </h3>
        </div>
        <span className="text-xs text-slate-400">
          {highlights.length}{' '}
          {highlights.length === 1 ? 'evidência destacada' : 'evidências destacadas'}
        </span>
      </div>

      {/* Filtro de Categorias de Engenharia Social / XAI */}
      {highlights.length > 0 && (
        <div className="px-4 py-2.5 bg-slate-900/40 border-b border-slate-800/80 flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSelectedCategory('all')}
            className={`px-2.5 py-1 rounded-md text-xs font-medium border transition-all ${
              selectedCategory === 'all'
                ? 'bg-indigo-500/25 border-indigo-500/60 text-indigo-200'
                : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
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
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border transition-all ${
                  isSelected
                    ? style.badge + ' ring-1 ring-white/20'
                    : 'bg-slate-900/90 border-slate-800 text-slate-300 hover:border-slate-700'
                }`}
              >
                <span className={`w-2 h-2 rounded-full ${style.dot}`} />
                <span>{style.title}</span>
                <span className="opacity-75">({count})</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Corpo do E-mail Renderizado com Highlights Interativos */}
      <div className="p-5 text-sm leading-7 text-slate-200 whitespace-pre-wrap font-sans selection:bg-indigo-500/30">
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
              className={`px-1.5 py-0.5 mx-0.5 rounded cursor-pointer transition-all inline ${style.mark} ${
                isSelected ? 'ring-2 ring-white/40 shadow-md' : ''
              }`}
              title={`${hl.label} (Peso: ${Math.round(hl.weight * 100)}%) — ${hl.reason}`}
            >
              {seg.text}
            </mark>
          );
        })}
      </div>

      {/* Painel de Inspeção Detalhada do Token / Gatilho Selecionado */}
      {activeHighlight ? (
        <div className="px-4 py-3 bg-slate-900/90 border-t border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`text-[11px] font-semibold px-2 py-0.5 rounded border ${
                  (CATEGORY_STYLES[activeHighlight.category] || CATEGORY_STYLES.transformer_attention).badge
                }`}
              >
                {activeHighlight.label}
              </span>
              <span className="text-xs font-mono font-semibold text-white bg-slate-800 px-2 py-0.5 rounded">
                &ldquo;{activeHighlight.text}&rdquo;
              </span>
              <span className="text-[11px] font-mono text-slate-400">
                {activeHighlight.mitre}
              </span>
            </div>
            <p className="text-xs text-slate-300">{activeHighlight.reason}</p>
          </div>

          <div className="flex items-center gap-4 shrink-0 text-right">
            <div>
              <span className="block text-[10px] uppercase tracking-wider text-slate-400">
                Impacto XAI
              </span>
              <span className="text-sm font-bold font-mono text-indigo-300">
                {Math.round(activeHighlight.weight * 100)}%
              </span>
            </div>
            {activeHighlight.transformer_saliency !== undefined &&
              activeHighlight.transformer_saliency !== null && (
                <div>
                  <span className="block text-[10px] uppercase tracking-wider text-slate-400">
                    Gradiente [CLS]
                  </span>
                  <span className="text-sm font-bold font-mono text-sky-300">
                    {(activeHighlight.transformer_saliency * 100).toFixed(0)}%
                  </span>
                </div>
              )}
          </div>
        </div>
      ) : (
        <div className="px-4 py-2.5 bg-slate-900/60 border-t border-slate-800/80 flex items-center gap-2 text-xs text-slate-400">
          <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
          <span>
            {highlights.length > 0
              ? 'Passe o mouse ou clique sobre qualquer trecho destacado no e-mail acima para inspecionar a justificativa XAI e o mapeamento MITRE ATT&CK.'
              : verdict === 'Legítimo'
              ? 'Nenhum gatilho de manipulação psicológica, link suspeito ou termo de coerção foi detectado neste e-mail.'
              : 'Análise concluída pelo modelo Transformer.'}
          </span>
        </div>
      )}
    </div>
  );
}

