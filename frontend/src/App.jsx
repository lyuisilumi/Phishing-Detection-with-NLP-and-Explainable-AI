import React, { useState, useEffect } from 'react';
import {
  Shield,
  GraduationCap,
  Server,
  AlertCircle,
  CheckCircle2,
  Sparkles,
} from 'lucide-react';
import EmailSimulator from './components/EmailSimulator';
import ResultDashboard from './components/ResultDashboard';
import { analyzeEmail, fetchAvailableModels, checkBackendHealth } from './services/api';
import { SAMPLE_EMAILS, DEFAULT_MODELS } from './data/sampleEmails';

const applyFrontendModelMetrics = (model) => {
  if (!model) return model;
  const local = DEFAULT_MODELS.find((d) => d.id === model.id);
  if (!local) return model;
  return {
    ...model,
    accuracy: local.accuracy,
    precision: local.precision,
    recall: local.recall,
    f1_score: local.f1_score,
    badge: local.badge,
    description: local.description,
  };
};

export default function App() {
  const initialSample = SAMPLE_EMAILS[0];

  const [senderName, setSenderName] = useState(initialSample.senderName);
  const [senderEmail, setSenderEmail] = useState(initialSample.senderEmail);
  const [subject, setSubject] = useState(initialSample.subject);
  const [body, setBody] = useState(initialSample.body);
  const [selectedModel, setSelectedModel] = useState('distilbert');
  const [activeSampleId, setActiveSampleId] = useState(initialSample.id);

  const [models, setModels] = useState(DEFAULT_MODELS);
  const [backendOnline, setBackendOnline] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [analyzedBody, setAnalyzedBody] = useState('');

  useEffect(() => {
    checkBackendHealth()
      .then(() => setBackendOnline(true))
      .catch(() => setBackendOnline(false));

    fetchAvailableModels()
      .then((data) => {
        if (data?.models?.length) {
          setModels(data.models.map(applyFrontendModelMetrics));
        }
      })
      .catch(() => {
        // mantém DEFAULT_MODELS caso back-end ainda esteja iniciando
      });
  }, []);

  const handleSelectSample = (sample) => {
    setActiveSampleId(sample.id);
    setSenderName(sample.senderName);
    setSenderEmail(sample.senderEmail);
    setSubject(sample.subject);
    setBody(sample.body);
    setError(null);
  };

  const handleClear = () => {
    setActiveSampleId(null);
    setSenderName('');
    setSenderEmail('');
    setSubject('');
    setBody('');
    setResult(null);
    setAnalyzedBody('');
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!body.trim()) return;
    setIsLoading(true);
    setError(null);

    const formattedSender =
      senderName.trim() && senderEmail.trim()
        ? `${senderName.trim()} <${senderEmail.trim()}>`
        : senderName.trim() || senderEmail.trim() || '';

    try {
      const data = await analyzeEmail({
        sender: formattedSender,
        subject: subject.trim(),
        body,
        model: selectedModel,
      });
      setResult(
        data?.model_used
          ? { ...data, model_used: applyFrontendModelMetrics(data.model_used) }
          : data
      );
      setAnalyzedBody(body);
      setBackendOnline(true);
    } catch (err) {
      setError(
        err.message ||
          'Não foi possível conectar ao servidor FastAPI em http://127.0.0.1:8000.'
      );
      setBackendOnline(false);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      {/* Header Institucional do TCC */}
      <header className="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <Shield className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                  PhishGuard <span className="text-indigo-400">XAI</span>
                </h1>
                <span className="hidden md:inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-md bg-slate-800 text-slate-300 border border-slate-700">
                  <GraduationCap className="w-3.5 h-3.5 text-indigo-400" />
                  TCC Ciência da Computação
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Detecção de Phishing e Engenharia Social com Modelos Transformers (DistilBERT &amp; RoBERTa), Deep Learning (BiLSTM &amp; LSTM) e Explainable AI
              </p>
            </div>
          </div>

          {/* Status de Conexão com Back-end FastAPI */}
          <div className="flex items-center gap-3">
            <div
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium border ${
                backendOnline === true
                  ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                  : backendOnline === false
                  ? 'bg-rose-500/10 text-rose-300 border-rose-500/30'
                  : 'bg-slate-800 text-slate-400 border-slate-700'
              }`}
            >
              <Server className="w-3.5 h-3.5" />
              <span>
                API FastAPI:{' '}
                {backendOnline === true
                  ? 'Online (127.0.0.1:8000)'
                  : backendOnline === false
                  ? 'Offline'
                  : 'Verificando...'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Conteúdo Principal: Grid Duplo (Simulador de E-mail à Esquerda | Dashboard XAI à Direita) */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {error && (
          <div className="mb-5 p-4 rounded-xl bg-rose-500/15 border border-rose-500/40 text-rose-200 flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-sm">
              <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
              <span>
                <strong>Erro na comunicação com o Back-end:</strong> {error}
              </span>
            </div>
            <button
              type="button"
              onClick={handleAnalyze}
              className="px-3 py-1 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-xs font-semibold border border-rose-500/40 shrink-0"
            >
              Tentar Novamente
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Coluna 1: Simulador de Cliente de E-mail (Passo 2) */}
          <div className="lg:col-span-6">
            <EmailSimulator
              senderName={senderName}
              setSenderName={setSenderName}
              senderEmail={senderEmail}
              setSenderEmail={setSenderEmail}
              subject={subject}
              setSubject={setSubject}
              body={body}
              setBody={setBody}
              selectedModel={selectedModel}
              setSelectedModel={setSelectedModel}
              models={models}
              isLoading={isLoading}
              onAnalyze={handleAnalyze}
              onClear={handleClear}
              onSelectSample={handleSelectSample}
              activeSampleId={activeSampleId}
            />
          </div>

          {/* Coluna 2: Dashboard de Resultados e XAI (Passo 3) */}
          <div className="lg:col-span-6">
            <ResultDashboard result={result} analyzedBody={analyzedBody} />
          </div>
        </div>
      </main>

      {/* Rodapé Acadêmico */}
      <footer className="border-t border-slate-900 bg-slate-950 py-4 px-6 text-center text-xs text-slate-500">
        Ambiente de Demonstração Prática — Detecção de Phishing com Transformers (DistilBERT / RoBERTa), Deep Learning (BiLSTM / LSTM), Engenharia Social e Explainable AI (XAI)
      </footer>
    </div>
  );
}

