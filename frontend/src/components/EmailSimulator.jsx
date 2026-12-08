import React, { memo, useState, useMemo, useCallback } from 'react';
import {
  Mail,
  User,
  AtSign,
  FileText,
  Loader2,
  RotateCcw,
  Reply,
  Forward,
  Code2,
  Play,
} from 'lucide-react';
import { SAMPLE_EMAILS } from '../data/sampleEmails';

const getLanguageBadge = (tag = '') => {
  const match = tag.match(/\(([^)]+)\)/);
  return match ? match[1] : tag;
};

function EmailSimulator({
  selectedModel,
  onSelectModel,
  models,
  isLoading,
  onAnalyze,
  onClearResult,
}) {
  const initialSample = SAMPLE_EMAILS[0];

  const [senderName, setSenderName] = useState(initialSample.senderName);
  const [senderEmail, setSenderEmail] = useState(initialSample.senderEmail);
  const [subject, setSubject] = useState(initialSample.subject);
  const [body, setBody] = useState(initialSample.body);
  const [activeSampleId, setActiveSampleId] = useState(initialSample.id);
  const [showSmtpHeaders, setShowSmtpHeaders] = useState(false);

  const wordCount = useMemo(
    () => (body.trim() ? body.trim().split(/\s+/).length : 0),
    [body]
  );

  const { transformerModels, dlModels } = useMemo(() => {
    const transformers = [];
    const dl = [];
    for (const m of models) {
      if (m.family === 'deep_learning') {
        dl.push(m);
      } else {
        transformers.push(m);
      }
    }
    return { transformerModels: transformers, dlModels: dl };
  }, [models]);

  const handleSelectSample = useCallback((sample) => {
    setActiveSampleId(sample.id);
    setSenderName(sample.senderName);
    setSenderEmail(sample.senderEmail);
    setSubject(sample.subject);
    setBody(sample.body);
  }, []);

  const handleClear = useCallback(() => {
    setActiveSampleId(null);
    setSenderName('');
    setSenderEmail('');
    setSubject('');
    setBody('');
    onClearResult();
  }, [onClearResult]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!body.trim() || isLoading) return;
    onAnalyze({ senderName, senderEmail, subject, body });
  };

  return (
    <div className="flex flex-col rounded-lg border border-[#242c3d] bg-[#131823]">
      {/* Cabeçalho do Simulador com Seletor Compacto de Arquitetura */}
      <div className="px-4 py-3 border-b border-[#242c3d] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
          <Mail className="w-4 h-4 text-slate-400" />
          <span>Simulador de Cliente de E-mail</span>
        </div>

        <div className="flex items-center gap-2 min-w-0">
          <label
            htmlFor="model-select"
            className="text-[11px] font-medium uppercase tracking-wider text-slate-400 shrink-0"
          >
            Modelo
          </label>
          <select
            id="model-select"
            value={selectedModel}
            onChange={(e) => onSelectModel(e.target.value)}
            disabled={isLoading}
            className="max-w-[270px] sm:max-w-[310px] text-xs font-medium rounded-md bg-[#0f141e] border border-[#242c3d] hover:border-[#334057] text-slate-100 px-2.5 py-1.5 focus:outline-none focus:border-blue-500 transition-colors disabled:opacity-60"
          >
            <optgroup label="Transformers (DistilBERT & RoBERTa)">
              {transformerModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({(m.accuracy * 100).toFixed(2)}%)
                </option>
              ))}
            </optgroup>
            {dlModels.length > 0 && (
              <optgroup label="Deep Learning (BiLSTM & LSTM)">
                {dlModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({(m.accuracy * 100).toFixed(2)}%)
                  </option>
                ))}
              </optgroup>
            )}
          </select>
        </div>
      </div>

      {/* Seção Compacta: Exemplos Rápidos para Teste (Opção A: 5 cenários em grid de 2 colunas) */}
      <div className="px-4 py-3 border-b border-[#242c3d] bg-[#0f141e]/60">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Exemplos Rápidos para Teste
          </span>

          <button
            type="button"
            onClick={handleClear}
            disabled={isLoading}
            className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-xs text-slate-400 hover:text-slate-100 hover:bg-[#1a2232] transition-colors disabled:opacity-50"
            title="Limpar todos os campos do e-mail"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Limpar E-mail</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 mt-2">
          {SAMPLE_EMAILS.map((sample, idx) => {
            const isPhish = sample.type === 'phishing';
            const isActive = activeSampleId === sample.id;
            const spanLast = idx === 4 && SAMPLE_EMAILS.length === 5;

            return (
              <button
                key={sample.id}
                type="button"
                onClick={() => handleSelectSample(sample)}
                className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-md border text-left text-xs transition-colors ${
                  spanLast ? 'sm:col-span-2' : ''
                } ${
                  isActive
                    ? isPhish
                      ? 'bg-rose-950/30 border-rose-500/40 text-slate-100'
                      : 'bg-emerald-950/30 border-emerald-500/40 text-slate-100'
                    : 'bg-[#131823] border-[#242c3d] text-slate-300 hover:bg-[#1a2232] hover:border-[#334057]'
                }`}
              >
                <span className="flex items-center gap-2 min-w-0">
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      isPhish ? 'bg-rose-500' : 'bg-emerald-500'
                    }`}
                  />
                  <span className="truncate font-medium">{sample.title}</span>
                </span>

                <span className="text-[10px] font-mono text-slate-400 shrink-0">
                  {getLanguageBadge(sample.tag)}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Formulário do Cliente de E-mail */}
      <form onSubmit={handleSubmit} className="flex flex-col">
        <div className="p-4 space-y-3.5">
          {/* Remetente (Nome + E-mail lado a lado) */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="sender-name"
                className="block text-[11px] font-medium uppercase tracking-wider text-slate-400 mb-1"
              >
                Nome do Remetente
              </label>
              <div className="relative">
                <User className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  id="sender-name"
                  type="text"
                  value={senderName}
                  onChange={(e) => setSenderName(e.target.value)}
                  placeholder="Ex: Central de Segurança Itaú"
                  className="w-full pl-8 pr-3 py-2 text-sm rounded-md bg-[#0f141e] border border-[#242c3d] text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-500 transition-colors"
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="sender-email"
                className="block text-[11px] font-medium uppercase tracking-wider text-slate-400 mb-1"
              >
                Endereço de E-mail (From)
              </label>
              <div className="relative">
                <AtSign className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  id="sender-email"
                  type="text"
                  value={senderEmail}
                  onChange={(e) => setSenderEmail(e.target.value)}
                  placeholder="Ex: alerta@itau-verifica.xyz"
                  className="w-full pl-8 pr-3 py-2 text-sm font-mono rounded-md bg-[#0f141e] border border-[#242c3d] text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-500 transition-colors"
                />
              </div>
            </div>
          </div>

          {/* Linha de Preview de Cabeçalho */}
          <div className="px-3 py-1.5 rounded-md bg-[#0f141e] border border-[#242c3d] flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <div className="flex items-center gap-1.5 min-w-0 truncate">
              <span className="text-slate-500">De:</span>
              <span className="text-slate-200 font-medium truncate">
                {senderName || 'Remetente Desconhecido'}
              </span>
              <span className="font-mono text-slate-300 truncate">
                &lt;{senderEmail || 'sem-remetente@dominio.com'}&gt;
              </span>
            </div>
            <span className="text-[11px] text-slate-500 shrink-0">
              Para: <span className="font-mono text-slate-400">voce@organizacao.com.br</span>
            </span>
          </div>

          {/* Assunto */}
          <div>
            <label
              htmlFor="email-subject"
              className="block text-[11px] font-medium uppercase tracking-wider text-slate-400 mb-1"
            >
              Assunto
            </label>
            <div className="relative">
              <FileText className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                id="email-subject"
                type="text"
                value={subject}
                onChange={(e) => setSubject(e.target.value)}
                placeholder="Ex: URGENTE: Sua conta foi bloqueada preventivamente!"
                className="w-full pl-8 pr-3 py-2 text-sm font-medium rounded-md bg-[#0f141e] border border-[#242c3d] text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-500 transition-colors"
              />
            </div>
          </div>

          {/* Corpo da Mensagem */}
          <div>
            <div className="flex items-center justify-between mb-1">
              <label
                htmlFor="email-body"
                className="text-[11px] font-medium uppercase tracking-wider text-slate-400"
              >
                Corpo da Mensagem (Body)
              </label>
              <span className="text-[11px] text-slate-400 font-mono tabular-nums">
                {wordCount} palavras · {body.length} caracteres
              </span>
            </div>

            <textarea
              id="email-body"
              rows={11}
              value={body}
              onChange={(e) => setBody(e.target.value)}
              placeholder="Insira ou cole aqui o conteúdo completo do e-mail recebido para análise..."
              required
              className="w-full min-h-[240px] p-3.5 text-sm leading-relaxed rounded-md bg-[#0f141e] border border-[#242c3d] text-slate-100 placeholder-slate-500 focus:outline-none focus:border-blue-500 transition-colors resize-y font-sans"
            />
          </div>

          {/* Bloco técnico opcional de Cabeçalhos SMTP simulados */}
          {showSmtpHeaders && (
            <div className="p-3 rounded-md bg-[#0f141e] border border-[#242c3d] font-mono text-[11px] text-slate-400 space-y-1 overflow-x-auto">
              <div>
                <span className="text-slate-500">From:</span>{' '}
                <span className="text-slate-200">
                  {senderName || 'Unknown'} &lt;{senderEmail || 'unknown@domain'}&gt;
                </span>
              </div>
              <div>
                <span className="text-slate-500">To:</span>{' '}
                <span className="text-slate-200">voce@organizacao.com.br</span>
              </div>
              <div>
                <span className="text-slate-500">Subject:</span>{' '}
                <span className="text-slate-200">{subject || '(sem assunto)'}</span>
              </div>
              <div>
                <span className="text-slate-500">X-PhishGuard-Model:</span>{' '}
                <span className="text-blue-400">{selectedModel}</span>
              </div>
            </div>
          )}
        </div>

        {/* Rodapé do Card: Ações Secundárias + Botão Principal */}
        <div className="px-4 py-3 border-t border-[#242c3d] bg-[#0f141e]/60 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setShowSmtpHeaders((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs transition-colors ${
                showSmtpHeaders
                  ? 'bg-[#1a2232] text-slate-100 border border-[#334057]'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-[#1a2232] border border-transparent'
              }`}
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>Cabeçalhos SMTP</span>
            </button>

            <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs text-slate-500 select-none">
              <Reply className="w-3.5 h-3.5" />
              <span>Responder</span>
            </span>

            <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs text-slate-500 select-none">
              <Forward className="w-3.5 h-3.5" />
              <span>Encaminhar</span>
            </span>
          </div>

          <button
            type="submit"
            disabled={isLoading || !body.trim()}
            className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md text-sm font-medium text-white bg-blue-600 hover:bg-blue-500 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isLoading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Analisando...</span>
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5" />
                <span>Analisar E-mail</span>
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}

export default memo(EmailSimulator);
