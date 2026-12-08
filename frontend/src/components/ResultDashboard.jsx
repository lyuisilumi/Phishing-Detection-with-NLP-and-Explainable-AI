import React, { memo } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  Activity,
  Cpu,
  Clock,
  AlertTriangle,
  Layers,
  Terminal,
} from 'lucide-react';
import XaiEmailViewer, { CATEGORY_STYLES } from './XaiEmailViewer';

const ArchitectureComparisonTable = memo(function ArchitectureComparisonTable({
  models = [],
  activeModelId,
  onSelectModel,
}) {
  return (
    <div className="rounded-lg bg-[#131823] border border-[#242c3d] overflow-hidden">
      <div className="px-4 py-3 border-b border-[#242c3d] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu className="w-4 h-4 text-slate-400" />
          <h3 className="text-[11px] font-medium uppercase tracking-wider text-slate-300">
            Comparativo de Arquiteturas (Transformers vs. Deep Learning)
          </h3>
        </div>
        <span className="text-[11px] text-slate-400">
          Clique para selecionar modelo
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-[#242c3d] bg-[#0f141e]/60 text-[10px] font-medium uppercase tracking-wider text-slate-400">
              <th className="py-2 px-3">Arquitetura</th>
              <th className="py-2 px-2">Família</th>
              <th className="py-2 px-2 text-right">Acc</th>
              <th className="py-2 px-2 text-right">Prec</th>
              <th className="py-2 px-2 text-right">Rec</th>
              <th className="py-2 px-3 text-right">F1</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#242c3d]">
            {models.map((m) => {
              const isSelected = m.id === activeModelId;
              const isDL = m.family === 'deep_learning';

              return (
                <tr
                  key={m.id}
                  onClick={() => onSelectModel?.(m.id)}
                  className={`cursor-pointer transition-colors ${
                    isSelected
                      ? 'bg-[#1a2232] text-slate-100'
                      : 'text-slate-300 hover:bg-[#1a2232]/60'
                  }`}
                >
                  <td className="py-2 px-3">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                          isSelected ? 'bg-blue-500' : 'bg-slate-600'
                        }`}
                      />
                      <span className="font-medium truncate">{m.name}</span>
                    </div>
                  </td>
                  <td className="py-2 px-2 whitespace-nowrap">
                    <span className="text-[11px] text-slate-400">
                      {isDL ? 'Deep Learning' : 'Transformer'}
                    </span>
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums">
                    {(m.accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-400">
                    {(m.precision * 100).toFixed(2)}%
                  </td>
                  <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-400">
                    {(m.recall * 100).toFixed(2)}%
                  </td>
                  <td className="py-2 px-3 text-right font-mono tabular-nums font-medium">
                    {(m.f1_score * 100).toFixed(2)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
});

const getRiskLevel = (isPhishing, phishingPctNum) => {
  if (!isPhishing) {
    return {
      label: phishingPctNum >= 35 ? 'Risco Moderado' : 'Risco Baixo',
      badge:
        phishingPctNum >= 35
          ? 'bg-amber-950/50 text-amber-300 border-amber-500/40'
          : 'bg-emerald-950/50 text-emerald-300 border-emerald-500/40',
    };
  }
  if (phishingPctNum >= 85) {
    return {
      label: 'Risco Crítico',
      badge: 'bg-rose-950/60 text-rose-300 border-rose-500/40',
    };
  }
  return {
    label: 'Risco Alto',
    badge: 'bg-rose-950/50 text-rose-300 border-rose-500/40',
  };
};

function ResultDashboard({
  result,
  analyzedBody,
  models = [],
  selectedModel,
  onSelectModel,
  analysisVersion,
}) {
  if (!result) {
    return (
      <div className="space-y-4">
        {/* Banner de Estado Inicial */}
        <div className="rounded-lg border border-[#242c3d] bg-[#131823] p-5">
          <div className="flex items-start justify-between gap-4">
            <div>
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400 block mb-1">
                Dashboard de Inferência NLP &amp; XAI
              </span>
              <h2 className="text-base font-semibold text-slate-100">
                Aguardando análise do e-mail
              </h2>
              <p className="text-xs text-slate-400 mt-1.5 leading-relaxed max-w-xl">
                Selecione um dos cenários de teste ou edite os campos do simulador ao lado e clique em{' '}
                <span className="text-slate-200 font-medium">Analisar E-mail</span> para inspecionar o veredito, os vetores de engenharia social e as evidências XAI no texto.
              </p>
            </div>
            <span className="px-2 py-1 rounded-md text-[11px] font-mono bg-[#0f141e] border border-[#242c3d] text-slate-400 shrink-0">
              Pronto
            </span>
          </div>
        </div>

        {/* Módulos de Inspeção Empilhados */}
        <div className="rounded-lg border border-[#242c3d] bg-[#131823] divide-y divide-[#242c3d]">
          <div className="px-4 py-3">
            <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Pipeline de Inspeção
            </span>
          </div>
          <div className="p-4 flex items-start justify-between gap-4">
            <div>
              <h3 className="text-xs font-semibold text-slate-200">1. Deep NLP</h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Classificação semântica com Transformers (DistilBERT / RoBERTa) e Redes Recorrentes (BiLSTM / LSTM).
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500 shrink-0">Encoder</span>
          </div>
          <div className="p-4 flex items-start justify-between gap-4">
            <div>
              <h3 className="text-xs font-semibold text-slate-200">2. Engenharia Social</h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Extração de 33 features comportamentais, estruturais, URLs e léxicos de coerção.
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500 shrink-0">33 features</span>
          </div>
          <div className="p-4 flex items-start justify-between gap-4">
            <div>
              <h3 className="text-xs font-semibold text-slate-200">3. XAI Visual</h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Mapeamento de palavras, links, saliência Input×Gradient e táticas MITRE ATT&amp;CK.
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500 shrink-0">Atribuição</span>
          </div>
        </div>

        {/* Tabela Comparativa de Arquiteturas */}
        <ArchitectureComparisonTable
          models={models}
          activeModelId={selectedModel}
          onSelectModel={onSelectModel}
        />
      </div>
    );
  }

  const isPhishing = result.label === 1 || result.verdict === 'Phishing';
  const phishingPctNum = Number(
    result.phishing_percentage ?? result.phishing_probability * 100
  );
  const phishingPct = phishingPctNum.toFixed(2);
  const legitPct = (100 - phishingPctNum).toFixed(2);
  const confidencePct = Number(
    result.confidence_percentage ?? result.confidence * 100
  ).toFixed(2);

  const risk = getRiskLevel(isPhishing, phishingPctNum);
  const tacticEntries = Object.entries(result.tactic_scores || {});
  const highlightsCount = result.highlights?.length ?? 0;
  const activeTactics = result.social_features_summary?.active_tactics_count ?? 0;
  const anomaliesCount = result.header_anomalies?.length ?? 0;

  const summaryReason = isPhishing
    ? `Detectadas ${highlightsCount} evidência(s) XAI, ${activeTactics} tática(s) de engenharia social ativa(s) e ${anomaliesCount} anomalia(s) de cabeçalho.`
    : `Nenhuma ameaça predominante identificada (${activeTactics} tática(s) ativa(s) e ${anomaliesCount} anomalia(s) de cabeçalho).`;

  const activeModelId = result.model_used?.id || selectedModel;

  return (
    <div className="space-y-4">
      {/* Banner de Veredito */}
      <div
        className={`rounded-lg border bg-[#131823] p-5 ${
          isPhishing ? 'border-rose-500/40' : 'border-emerald-500/40'
        }`}
      >
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 pb-4 border-b border-[#242c3d]">
          <div className="flex items-start gap-3">
            <div
              className={`w-10 h-10 rounded-md flex items-center justify-center shrink-0 border ${
                isPhishing
                  ? 'bg-rose-950/50 border-rose-500/40 text-rose-400'
                  : 'bg-emerald-950/50 border-emerald-500/40 text-emerald-400'
              }`}
            >
              {isPhishing ? (
                <ShieldAlert className="w-5 h-5" />
              ) : (
                <ShieldCheck className="w-5 h-5" />
              )}
            </div>

            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Veredito
                </span>
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded border ${risk.badge}`}
                >
                  {risk.label}
                </span>
              </div>

              <h2
                className={`text-xl font-bold tracking-tight mt-0.5 ${
                  isPhishing ? 'text-rose-400' : 'text-emerald-400'
                }`}
              >
                {isPhishing ? 'PHISHING DETECTADO' : 'E-MAIL LEGÍTIMO'}
              </h2>

              <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                {summaryReason}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4 bg-[#0f141e] px-3.5 py-2.5 rounded-md border border-[#242c3d] shrink-0">
            <div>
              <span className="block text-[10px] uppercase tracking-wider text-slate-400">
                Prob. Phishing
              </span>
              <span
                className={`text-lg font-mono font-bold tabular-nums ${
                  isPhishing ? 'text-rose-400' : 'text-slate-200'
                }`}
              >
                {phishingPct}%
              </span>
            </div>
            <div className="h-7 w-[1px] bg-[#242c3d]" />
            <div>
              <span className="block text-[10px] uppercase tracking-wider text-slate-400">
                Confiança
              </span>
              <span
                className={`text-lg font-mono font-bold tabular-nums ${
                  isPhishing ? 'text-rose-300' : 'text-emerald-400'
                }`}
              >
                {confidencePct}%
              </span>
            </div>
          </div>
        </div>

        {/* Barra de Probabilidade Sólida */}
        <div className="mt-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-emerald-400 font-mono tabular-nums">
              Legítimo: {legitPct}%
            </span>
            <span className="text-rose-400 font-mono tabular-nums">
              Phishing: {phishingPct}%
            </span>
          </div>

          <div className="w-full h-2 rounded-sm bg-[#0f141e] overflow-hidden flex border border-[#242c3d]">
            <div
              style={{ width: `${legitPct}%` }}
              className="h-full bg-emerald-500"
            />
            <div
              style={{ width: `${phishingPct}%` }}
              className="h-full bg-rose-500"
            />
          </div>
        </div>

        {/* Metadados da Inferência */}
        <div className="mt-4 pt-3 border-t border-[#242c3d] flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <div className="flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-slate-500" />
            <span>
              Modelo:{' '}
              <strong className="font-medium text-slate-200">
                {result.model_used?.name}
              </strong>
            </span>
          </div>
          <div className="flex items-center gap-4 font-mono text-[11px]">
            <span className="flex items-center gap-1">
              <Layers className="w-3.5 h-3.5 text-slate-500" />
              33 features
            </span>
            <span className="flex items-center gap-1 tabular-nums">
              <Clock className="w-3.5 h-3.5 text-slate-500" />
              {result.inference_time_ms} ms
            </span>
          </div>
        </div>
      </div>

      {/* Módulo XAI Visual */}
      <XaiEmailViewer
        key={analysisVersion}
        body={analyzedBody}
        highlights={result.highlights || []}
        verdict={result.verdict}
      />

      {/* Anomalias de Cabeçalho */}
      {result.header_anomalies && result.header_anomalies.length > 0 && (
        <div className="rounded-lg bg-[#131823] border border-[#242c3d] overflow-hidden">
          <div className="px-4 py-3 border-b border-[#242c3d] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-400" />
              <h3 className="text-[11px] font-medium uppercase tracking-wider text-slate-300">
                Anomalias de Cabeçalho (Remetente &amp; Assunto)
              </h3>
            </div>
            <span className="text-xs font-mono text-amber-400">
              {result.header_anomalies.length}
            </span>
          </div>
          <div className="p-4 space-y-2">
            {result.header_anomalies.map((anom, idx) => (
              <div
                key={idx}
                className="p-2.5 rounded-md bg-[#0f141e] border border-[#242c3d] flex items-start gap-2.5"
              >
                <span
                  className={`text-[10px] font-mono uppercase px-1.5 py-0.5 rounded border shrink-0 mt-0.5 ${
                    anom.severity === 'high'
                      ? 'bg-rose-950/50 text-rose-300 border-rose-500/40'
                      : 'bg-amber-950/50 text-amber-300 border-amber-500/40'
                  }`}
                >
                  {anom.field}
                </span>
                <p className="text-xs text-slate-300 leading-relaxed">{anom.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Módulo: Engenharia Social */}
      <div className="rounded-lg bg-[#131823] border border-[#242c3d] overflow-hidden">
        <div className="px-4 py-3 border-b border-[#242c3d] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-slate-400" />
            <h3 className="text-[11px] font-medium uppercase tracking-wider text-slate-300">
              Engenharia Social — Vetor de Gatilhos
            </h3>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-300">
            Score: {Math.round((result.social_engineering_score || 0) * 100)}%
          </span>
        </div>

        <div className="p-4 space-y-2.5">
          {tacticEntries.map(([tacticKey, score]) => {
            const style = CATEGORY_STYLES[tacticKey] || CATEGORY_STYLES.transformer_attention;
            const pct = Math.round(score * 100);
            return (
              <div key={tacticKey} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">{style.title}</span>
                  <span className="font-mono tabular-nums text-slate-400">{pct}%</span>
                </div>
                <div className="w-full h-1.5 rounded-sm bg-[#0f141e] overflow-hidden">
                  <div
                    style={{ width: `${Math.max(pct, 2)}%` }}
                    className={`h-full ${pct > 0 ? style.bar : 'bg-[#242c3d]'}`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Módulo: Inspeção Estrutural (Deep NLP + FeatureExtractor) */}
      <div className="rounded-lg bg-[#131823] border border-[#242c3d] overflow-hidden">
        <div className="px-4 py-3 border-b border-[#242c3d] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-slate-400" />
            <h3 className="text-[11px] font-medium uppercase tracking-wider text-slate-300">
              Inspeção Estrutural &amp; Métricas do Modelo
            </h3>
          </div>
          <span className="text-[11px] font-mono text-slate-400">FeatureExtractor</span>
        </div>

        <div className="p-4 space-y-3">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div className="p-2.5 rounded-md bg-[#0f141e] border border-[#242c3d]">
              <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                Links / URLs
              </span>
              <span className="text-sm font-mono font-semibold tabular-nums text-slate-100">
                {result.social_features_summary?.num_links ?? 0}
              </span>
            </div>

            <div className="p-2.5 rounded-md bg-[#0f141e] border border-[#242c3d]">
              <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                Táticas Ativas
              </span>
              <span className="text-sm font-mono font-semibold tabular-nums text-slate-100">
                {result.social_features_summary?.active_tactics_count ?? 0} / 7
              </span>
            </div>

            <div className="p-2.5 rounded-md bg-[#0f141e] border border-[#242c3d]">
              <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                Credenciais
              </span>
              <span
                className={`text-xs font-semibold ${
                  result.social_features_summary?.has_sensitive_request
                    ? 'text-rose-400'
                    : 'text-emerald-400'
                }`}
              >
                {result.social_features_summary?.has_sensitive_request
                  ? 'Solicitado'
                  : 'Ausente'}
              </span>
            </div>

            <div className="p-2.5 rounded-md bg-[#0f141e] border border-[#242c3d]">
              <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                Ênfase
              </span>
              <span className="text-xs font-mono font-semibold tabular-nums text-slate-200">
                {result.social_features_summary?.num_exclamations ?? 0} ! ·{' '}
                {result.social_features_summary?.num_uppercase_words ?? 0} CAPS
              </span>
            </div>
          </div>

          <div className="px-3 py-2 rounded-md bg-[#0f141e] border border-[#242c3d] text-[11px] font-mono text-slate-300 flex flex-wrap items-center justify-between gap-2">
            <span className="text-slate-400">Benchmark TCC ({result.model_used?.name}):</span>
            <span className="tabular-nums">
              Acc {(result.model_used?.accuracy * 100).toFixed(2)}% · Prec{' '}
              {(result.model_used?.precision * 100).toFixed(2)}% · Rec{' '}
              {(result.model_used?.recall * 100).toFixed(2)}% · F1{' '}
              {(result.model_used?.f1_score * 100).toFixed(2)}%
            </span>
          </div>
        </div>
      </div>

      {/* Tabela Comparativa de Arquiteturas */}
      <ArchitectureComparisonTable
        models={models}
        activeModelId={activeModelId}
        onSelectModel={onSelectModel}
      />
    </div>
  );
}

export default memo(ResultDashboard);
