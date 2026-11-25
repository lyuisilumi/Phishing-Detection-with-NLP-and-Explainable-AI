import React from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  Activity,
  Cpu,
  Clock,
  AlertTriangle,
  CheckCircle2,
  Link2,
  BrainCircuit,
  Sparkles,
  Layers,
} from 'lucide-react';
import XaiEmailViewer, { CATEGORY_STYLES } from './XaiEmailViewer';

export default function ResultDashboard({ result, analyzedBody }) {
  if (!result) {
    return (
      <div className="h-full min-h-[420px] rounded-2xl border border-slate-800/80 bg-slate-900/50 p-8 flex flex-col items-center justify-center text-center backdrop-blur-sm">
        <div className="w-16 h-16 rounded-2xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center mb-4">
          <BrainCircuit className="w-8 h-8 text-indigo-400" />
        </div>
        <h2 className="text-lg font-bold text-slate-200 mb-2">
          Dashboard de Inferência NLP &amp; Explainable AI (XAI)
        </h2>
        <p className="text-sm text-slate-400 max-w-md leading-relaxed mb-6">
          Preencha os campos do simulador de e-mail ao lado (ou selecione um dos cenários de demonstração) e clique em{' '}
          <strong className="text-indigo-300">&ldquo;Analisar E-mail&rdquo;</strong> para visualizar o veredito, a probabilidade e os destaques de Engenharia Social.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 w-full max-w-lg text-left">
          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-400 block mb-1">
              1. Deep NLP
            </span>
            <p className="text-xs text-slate-400">
              Inferência neural com Transformers (DistilBERT / RoBERTa) e Deep Learning (BiLSTM / LSTM).
            </p>
          </div>
          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-purple-400 block mb-1">
              2. Eng. Social
            </span>
            <p className="text-xs text-slate-400">
              Extração de 33 variáveis comportamentais, estruturais e léxicos de coerção.
            </p>
          </div>
          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400 block mb-1">
              3. XAI Visual
            </span>
            <p className="text-xs text-slate-400">
              Destaque de palavras, links e táticas MITRE ATT&amp;CK que motivaram o modelo.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const isPhishing = result.label === 1 || result.verdict === 'Phishing';
  const phishingPct = Number(result.phishing_percentage ?? result.phishing_probability * 100).toFixed(2);
  const legitPct = (100 - Number(phishingPct)).toFixed(2);
  const confidencePct = Number(result.confidence_percentage ?? result.confidence * 100).toFixed(2);

  const tacticEntries = Object.entries(result.tactic_scores || {});

  return (
    <div className="space-y-5">
      {/* CARD 1: Veredito Principal e Medidor de Confiança / Probabilidade */}
      <div
        className={`rounded-2xl border p-5 shadow-2xl transition-all ${
          isPhishing
            ? 'bg-gradient-to-br from-rose-950/50 via-slate-900 to-slate-900 border-rose-500/40 shadow-rose-950/20'
            : 'bg-gradient-to-br from-emerald-950/50 via-slate-900 to-slate-900 border-emerald-500/40 shadow-emerald-950/20'
        }`}
      >
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div className="flex items-center gap-3.5">
            <div
              className={`w-14 h-14 rounded-2xl flex items-center justify-center shrink-0 border ${
                isPhishing
                  ? 'bg-rose-500/20 border-rose-500/40 text-rose-400'
                  : 'bg-emerald-500/20 border-emerald-500/40 text-emerald-400'
              }`}
            >
              {isPhishing ? (
                <ShieldAlert className="w-8 h-8" />
              ) : (
                <ShieldCheck className="w-8 h-8" />
              )}
            </div>

            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Veredito do Modelo
                </span>
                <span
                  className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${
                    isPhishing
                      ? 'bg-rose-500/20 text-rose-200 border-rose-500/40'
                      : 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40'
                  }`}
                >
                  {isPhishing ? 'Ameaça Detectada (Classe 1)' : 'E-mail Seguro (Classe 0)'}
                </span>
              </div>

              <h2
                className={`text-2xl sm:text-3xl font-extrabold tracking-tight mt-0.5 ${
                  isPhishing ? 'text-rose-400' : 'text-emerald-400'
                }`}
              >
                {isPhishing ? 'PHISHING DETECTADO' : 'E-MAIL LEGÍTIMO'}
              </h2>
            </div>
          </div>

          {/* Indicador Numérico de Confiança e Probabilidade */}
          <div className="flex items-center gap-4 sm:text-right bg-slate-950/60 px-4 py-2.5 rounded-xl border border-slate-800/80">
            <div>
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Confiança da Decisão
              </span>
              <span
                className={`text-2xl font-mono font-bold ${
                  isPhishing ? 'text-rose-300' : 'text-emerald-300'
                }`}
              >
                {confidencePct}%
              </span>
            </div>
            <div className="h-8 w-[1px] bg-slate-800" />
            <div>
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Prob. Phishing
              </span>
              <span className="text-lg font-mono font-semibold text-slate-200">
                {phishingPct}%
              </span>
            </div>
          </div>
        </div>

        {/* Barra de Probabilidade Visual (Legítimo vs Phishing) */}
        <div className="mt-4 space-y-2">
          <div className="flex items-center justify-between text-xs font-medium">
            <span className="text-emerald-400 flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Probabilidade Legítimo: <strong>{legitPct}%</strong>
            </span>
            <span className="text-rose-400 flex items-center gap-1.5">
              Probabilidade Phishing: <strong>{phishingPct}%</strong>
              <AlertTriangle className="w-3.5 h-3.5" />
            </span>
          </div>

          <div className="w-full h-3 rounded-full bg-slate-950 overflow-hidden flex border border-slate-800 p-0.5">
            <div
              style={{ width: `${legitPct}%` }}
              className="h-full bg-gradient-to-r from-emerald-500 to-teal-400 transition-all duration-500 rounded-l-full"
            />
            <div
              style={{ width: `${phishingPct}%` }}
              className="h-full bg-gradient-to-r from-amber-500 to-rose-600 transition-all duration-500 rounded-r-full"
            />
          </div>
        </div>

        {/* Metadados da Inferência */}
        <div className="mt-4 pt-3 border-t border-slate-800/70 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <div className="flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>
              Modelo: <strong className="text-slate-200">{result.model_used?.name}</strong>
            </span>
          </div>
          <div className="flex items-center gap-4">
            <span className="flex items-center gap-1">
              <Layers className="w-3.5 h-3.5 text-purple-400" />
              33 Features Sociais
            </span>
            <span className="flex items-center gap-1 font-mono">
              <Clock className="w-3.5 h-3.5 text-sky-400" />
              {result.inference_time_ms} ms
            </span>
          </div>
        </div>
      </div>

      {/* CARD 2: Visualização do Corpo do E-mail com Destaques XAI (Requisito Principal Passo 3) */}
      <XaiEmailViewer
        body={analyzedBody}
        highlights={result.highlights || []}
        verdict={result.verdict}
      />

      {/* CARD 3: Anomalias de Cabeçalho (Remetente / Assunto) se existirem */}
      {result.header_anomalies && result.header_anomalies.length > 0 && (
        <div className="rounded-xl bg-slate-900/90 border border-amber-500/30 p-4 space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-300">
            <AlertTriangle className="w-4 h-4 text-amber-400" />
            <span>Anomalias Detectadas no Cabeçalho (Remetente &amp; Assunto)</span>
          </div>
          <div className="space-y-2">
            {result.header_anomalies.map((anom, idx) => (
              <div
                key={idx}
                className="p-3 rounded-lg bg-slate-950/70 border border-slate-800 flex items-start gap-3"
              >
                <span
                  className={`text-[10px] font-bold uppercase px-2 py-0.5 rounded shrink-0 mt-0.5 ${
                    anom.severity === 'high'
                      ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                      : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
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

      {/* CARD 4: Perfil de Táticas de Engenharia Social & Estatísticas Extraídas */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Vetor de Manipulação Psicológica */}
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200 flex items-center gap-1.5">
              <Activity className="w-4 h-4 text-indigo-400" />
              Gatilhos de Engenharia Social
            </h3>
            <span className="text-[11px] font-mono text-slate-400">
              Score: {Math.round((result.social_engineering_score || 0) * 100)}%
            </span>
          </div>

          <div className="space-y-2.5">
            {tacticEntries.map(([tacticKey, score]) => {
              const style = CATEGORY_STYLES[tacticKey] || CATEGORY_STYLES.transformer_attention;
              const pct = Math.round(score * 100);
              return (
                <div key={tacticKey} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-300 font-medium">{style.title}</span>
                    <span className="font-mono text-slate-400">{pct}%</span>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-slate-950 overflow-hidden">
                    <div
                      style={{ width: `${Math.max(pct, 3)}%` }}
                      className={`h-full transition-all duration-500 ${
                        pct > 0 ? style.bar : 'bg-slate-800'
                      }`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Resumo Técnico das Features Estruturais (FeatureExtractor) */}
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4 flex flex-col justify-between space-y-3">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200 flex items-center gap-1.5 mb-3">
              <Sparkles className="w-4 h-4 text-indigo-400" />
              Inspeção Estrutural (FeatureExtractor)
            </h3>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                  Links / URLs Detectadas
                </span>
                <span className="text-base font-mono font-bold text-slate-100">
                  {result.social_features_summary?.num_links ?? 0}
                </span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                  Táticas Ativas
                </span>
                <span className="text-base font-mono font-bold text-slate-100">
                  {result.social_features_summary?.active_tactics_count ?? 0} / 7
                </span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                  Pedido de Credenciais
                </span>
                <span
                  className={`text-xs font-bold ${
                    result.social_features_summary?.has_sensitive_request
                      ? 'text-rose-400'
                      : 'text-emerald-400'
                  }`}
                >
                  {result.social_features_summary?.has_sensitive_request ? 'Detectado' : 'Ausente'}
                </span>
              </div>

              <div className="p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <span className="text-[10px] uppercase tracking-wider text-slate-400 block">
                  Exclamações / Caixa Alta
                </span>
                <span className="text-xs font-mono font-bold text-slate-200">
                  {result.social_features_summary?.num_exclamations ?? 0} &apos;!&apos; •{' '}
                  {result.social_features_summary?.num_uppercase_words ?? 0} CAPS
                </span>
              </div>
            </div>
          </div>

          <div className="p-2.5 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-[11px] text-indigo-200 leading-relaxed">
            <strong>Métricas do Modelo no TCC:</strong> Acurácia{' '}
            {(result.model_used?.accuracy * 100).toFixed(2)}% • Precisão{' '}
            {(result.model_used?.precision * 100).toFixed(2)}% • Recall{' '}
            {(result.model_used?.recall * 100).toFixed(2)}% • F1{' '}
            {(result.model_used?.f1_score * 100).toFixed(2)}%
          </div>
        </div>
      </div>
    </div>
  );
}

