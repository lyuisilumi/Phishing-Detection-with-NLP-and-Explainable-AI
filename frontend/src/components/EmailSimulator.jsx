import React from 'react';
import {
  Mail,
  User,
  AtSign,
  FileText,
  Sparkles,
  Loader2,
  RotateCcw,
  Reply,
  Forward,
  Trash2,
  ShieldAlert,
  Cpu,
  Clock,
  Paperclip,
} from 'lucide-react';
import { SAMPLE_EMAILS } from '../data/sampleEmails';

export default function EmailSimulator({
  senderName,
  setSenderName,
  senderEmail,
  setSenderEmail,
  subject,
  setSubject,
  body,
  setBody,
  selectedModel,
  setSelectedModel,
  models,
  isLoading,
  onAnalyze,
  onClear,
  onSelectSample,
  activeSampleId,
}) {
  const handleSubmit = (e) => {
    e.preventDefault();
    onAnalyze();
  };

  // Gera iniciais do remetente para o avatar do cliente de e-mail
  const getInitials = (name) => {
    if (!name || !name.trim()) return 'RM';
    const parts = name.trim().split(/\s+/);
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  };

  const wordCount = body.trim() ? body.trim().split(/\s+/).length : 0;
  const transformerModels = models.filter((m) => m.family !== 'deep_learning');
  const dlModels = models.filter((m) => m.family === 'deep_learning');

  const renderModelCard = (m, isDeepLearning = false) => {
    const active = selectedModel === m.id;
    return (
      <button
        key={m.id}
        type="button"
        onClick={() => setSelectedModel(m.id)}
        className={`text-left p-2.5 rounded-lg border transition-all ${
          active
            ? isDeepLearning
              ? 'bg-cyan-600/15 border-cyan-500/60 text-white shadow-sm'
              : 'bg-indigo-600/15 border-indigo-500/60 text-white shadow-sm'
            : 'bg-slate-900/70 border-slate-800 text-slate-300 hover:bg-slate-800/70 hover:border-slate-700'
        }`}
      >
        <div className="flex items-center justify-between gap-1">
          <span className="text-xs font-semibold truncate">{m.name}</span>
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              active
                ? isDeepLearning
                  ? 'bg-cyan-400'
                  : 'bg-indigo-400'
                : 'bg-slate-700'
            }`}
          />
        </div>
        <div className="mt-1 flex items-center gap-2 text-[11px] text-slate-400">
          <span>Acc: <strong className="text-slate-200">{(m.accuracy * 100).toFixed(2)}%</strong></span>
          <span>•</span>
          {isDeepLearning ? (
            <span>Rec: <strong className="text-slate-200">{(m.recall * 100).toFixed(2)}%</strong></span>
          ) : (
            <span>Prec: <strong className="text-slate-200">{(m.precision * 100).toFixed(2)}%</strong></span>
          )}
          <span>•</span>
          <span>F1: <strong className="text-slate-200">{(m.f1_score * 100).toFixed(2)}%</strong></span>
        </div>
      </button>
    );
  };

  return (
    <div className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/90 shadow-2xl overflow-hidden backdrop-blur-sm">
      {/* Barra de Título da Janela (Estilo Cliente de E-mail Desktop) */}
      <div className="flex items-center justify-between px-4 py-3 bg-slate-950/90 border-b border-slate-800">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full bg-rose-500/80 inline-block" />
            <span className="w-3 h-3 rounded-full bg-amber-500/80 inline-block" />
            <span className="w-3 h-3 rounded-full bg-emerald-500/80 inline-block" />
          </div>
          <div className="h-4 w-[1px] bg-slate-800 mx-1" />
          <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
            <Mail className="w-4 h-4 text-indigo-400" />
            <span>Simulador de Cliente de E-mail — Caixa de Entrada</span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium bg-indigo-500/10 text-indigo-300 border border-indigo-500/20">
            <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 animate-pulse" />
            Módulo de Inspeção Ativo
          </span>
        </div>
      </div>

      {/* Barra de Cenários Rápidos para Demonstração na Banca */}
      <div className="px-4 py-2.5 bg-slate-900/70 border-b border-slate-800/80 flex flex-wrap items-center gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mr-1">
          Exemplos p/ Teste:
        </span>
        {SAMPLE_EMAILS.map((sample) => {
          const isPhish = sample.type === 'phishing';
          const isActive = activeSampleId === sample.id;
          return (
            <button
              key={sample.id}
              type="button"
              onClick={() => onSelectSample(sample)}
              className={`text-xs px-2.5 py-1 rounded-lg border transition-all flex items-center gap-1.5 ${
                isActive
                  ? isPhish
                    ? 'bg-rose-500/20 border-rose-500/50 text-rose-200 font-medium shadow-sm'
                    : 'bg-emerald-500/20 border-emerald-500/50 text-emerald-200 font-medium shadow-sm'
                  : 'bg-slate-800/60 border-slate-700/70 text-slate-300 hover:bg-slate-800 hover:border-slate-600'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isPhish ? 'bg-rose-400' : 'bg-emerald-400'
                }`}
              />
              <span>{sample.title}</span>
              <span className="text-[10px] opacity-70">({sample.tag.split(' ')[1].replace(/[()]/g, '')})</span>
            </button>
          );
        })}
      </div>

      {/* Toolbar de Ações Simulada de Cliente de E-mail */}
      <div className="px-4 py-2 bg-slate-900/40 border-b border-slate-800/70 flex items-center justify-between text-xs text-slate-400">
        <div className="flex items-center gap-1 sm:gap-2">
          <span className="inline-flex items-center gap-1.5 px-2 py-1 rounded text-slate-500 cursor-default select-none">
            <Reply className="w-3.5 h-3.5" /> Responder
          </span>
          <span className="inline-flex items-center gap-1.5 px-2 py-1 rounded text-slate-500 cursor-default select-none">
            <Forward className="w-3.5 h-3.5" /> Encaminhar
          </span>
          <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-1 rounded text-slate-500 cursor-default select-none">
            <ShieldAlert className="w-3.5 h-3.5" /> Cabeçalhos SMTP
          </span>
        </div>

        <button
          type="button"
          onClick={onClear}
          disabled={isLoading}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs text-slate-300 hover:text-white hover:bg-slate-800 transition-colors disabled:opacity-50"
          title="Limpar todos os campos do e-mail"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Limpar E-mail
        </button>
      </div>

      {/* Formulário Principal do Simulador de E-mail */}
      <form onSubmit={handleSubmit} className="p-5 space-y-4 flex-1 flex flex-col">
        {/* Seção do Cabeçalho do E-mail Recebido */}
        <div className="rounded-xl bg-slate-950/60 border border-slate-800/90 p-4 space-y-3.5">
          {/* Linha do Remetente com Avatar */}
          <div className="flex items-start gap-3.5">
            <div className="w-10 h-10 rounded-full bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center text-sm font-bold text-white shadow-md shrink-0 mt-1">
              {getInitials(senderName)}
            </div>

            <div className="flex-1 grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Nome do Remetente */}
              <div>
                <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                  Nome do Remetente (Display Name)
                </label>
                <div className="relative">
                  <User className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={senderName}
                    onChange={(e) => setSenderName(e.target.value)}
                    placeholder="Ex: Central de Segurança Itaú"
                    className="w-full pl-9 pr-3 py-2 text-sm rounded-lg bg-slate-900 border border-slate-700/80 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all"
                  />
                </div>
              </div>

              {/* Endereço de E-mail do Remetente */}
              <div>
                <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                  Endereço de E-mail (From)
                </label>
                <div className="relative">
                  <AtSign className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={senderEmail}
                    onChange={(e) => setSenderEmail(e.target.value)}
                    placeholder="Ex: alerta@itau-verifica.xyz"
                    className="w-full pl-9 pr-3 py-2 text-sm font-mono rounded-lg bg-slate-900 border border-slate-700/80 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Linha de Metadados de Destinatário / Formato do Remetente */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-800/60 text-xs text-slate-400">
            <div className="flex items-center gap-2 truncate">
              <span className="text-slate-500 font-medium">De:</span>
              <span className="text-slate-200 font-medium truncate">
                {senderName || 'Remetente Desconhecido'}
              </span>
              <span className="font-mono text-indigo-300/90 bg-indigo-500/10 px-1.5 py-0.5 rounded border border-indigo-500/20 truncate">
                &lt;{senderEmail || 'sem-remetente@dominio.com'}&gt;
              </span>
            </div>
            <div className="flex items-center gap-3 text-[11px] text-slate-500">
              <span>Para: <strong className="text-slate-400 font-normal">voce@organizacao.com.br</strong></span>
              <span className="hidden md:inline-flex items-center gap-1">
                <Clock className="w-3 h-3" /> Recebido agora
              </span>
            </div>
          </div>

          {/* Campo de Assunto (Subject) */}
          <div className="pt-2 border-t border-slate-800/60">
            <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
              Assunto do E-mail (Subject)
            </label>
            <div className="relative">
              <FileText className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={subject}
                onChange={(e) => setSubject(e.target.value)}
                placeholder="Ex: URGENTE: Sua conta foi bloqueada preventivamente!"
                className="w-full pl-9 pr-3 py-2.5 text-sm font-medium rounded-lg bg-slate-900 border border-slate-700/80 text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all"
              />
            </div>
          </div>
        </div>

        {/* Seletor de Arquitetura de IA (Transformers & Deep Learning) */}
        <div className="rounded-xl bg-slate-950/40 border border-slate-800/80 p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <Cpu className="w-3.5 h-3.5 text-indigo-400" />
              Arquitetura de IA (Transformers &amp; Deep Learning)
            </label>
            <span className="text-[11px] text-slate-400">
              {models.find((m) => m.id === selectedModel)?.badge}
            </span>
          </div>

          <div className="space-y-1.5">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-indigo-300/90">
              Transformers (DistilBERT &amp; RoBERTa)
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {transformerModels.map((m) => renderModelCard(m, false))}
            </div>
          </div>

          {dlModels.length > 0 && (
            <div className="space-y-1.5 pt-1 border-t border-slate-800/70">
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-cyan-300/90">
                Deep Learning — Redes Recorrentes (BiLSTM &amp; LSTM)
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {dlModels.map((m) => renderModelCard(m, true))}
              </div>
            </div>
          )}
        </div>

        {/* Corpo do E-mail (Body Textarea) */}
        <div className="flex-1 flex flex-col">
          <div className="flex items-center justify-between mb-1.5">
            <label className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <Paperclip className="w-3.5 h-3.5 text-slate-400" />
              Corpo da Mensagem (Body — Entrada Principal de Inferência e XAI)
            </label>
            <span className="text-[11px] text-slate-400 font-mono">
              {wordCount} palavras • {body.length} caracteres
            </span>
          </div>

          <textarea
            rows={10}
            value={body}
            onChange={(e) => setBody(e.target.value)}
            placeholder="Insira ou cole aqui o conteúdo completo do e-mail recebido para análise..."
            required
            className="w-full flex-1 min-h-[220px] p-4 text-sm leading-relaxed rounded-xl bg-slate-950/90 border border-slate-700/80 text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all resize-y font-sans"
          />
        </div>

        {/* Botão de Ação Principal com Estado de Loading (Spinner) */}
        <div className="pt-1 flex items-center justify-between gap-4">
          <p className="text-xs text-slate-400 hidden sm:block">
            Extração em tempo real de <strong className="text-slate-200">33 features de Engenharia Social</strong> + Saliência <strong className="text-slate-200">Input×Gradient</strong>.
          </p>

          <button
            type="submit"
            disabled={isLoading || !body.trim()}
            className="w-full sm:w-auto min-w-[220px] inline-flex items-center justify-center gap-2.5 px-6 py-3 rounded-xl font-semibold text-sm text-white bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 active:scale-[0.99] shadow-lg shadow-indigo-600/25 transition-all disabled:opacity-60 disabled:cursor-not-allowed"
          >
            {isLoading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin text-indigo-200" />
                <span>Analisando com IA...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4 text-indigo-200" />
                <span>Analisar E-mail</span>
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}

