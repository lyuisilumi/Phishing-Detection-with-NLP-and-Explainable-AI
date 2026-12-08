import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Shield, AlertCircle } from 'lucide-react';
import EmailSimulator from './components/EmailSimulator';
import ResultDashboard from './components/ResultDashboard';
import { analyzeEmail, fetchAvailableModels, checkBackendHealth } from './services/api';
import { DEFAULT_MODELS } from './data/sampleEmails';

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
  const [selectedModel, setSelectedModel] = useState('distilbert');
  const [models, setModels] = useState(DEFAULT_MODELS);
  const [backendOnline, setBackendOnline] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [analyzedBody, setAnalyzedBody] = useState('');
  const [analysisVersion, setAnalysisVersion] = useState(0);

  const lastRequestRef = useRef(null);

  useEffect(() => {
    let cancelled = false;

    Promise.allSettled([checkBackendHealth(), fetchAvailableModels()]).then(
      ([healthRes, modelsRes]) => {
        if (cancelled) return;

        setBackendOnline(healthRes.status === 'fulfilled');

        if (modelsRes.status === 'fulfilled' && modelsRes.value?.models?.length) {
          setModels(modelsRes.value.models.map(applyFrontendModelMetrics));
        }
      }
    );

    return () => {
      cancelled = true;
    };
  }, []);

  const runAnalysis = useCallback(async (payload) => {
    if (!payload?.body?.trim()) return;

    lastRequestRef.current = payload;
    setIsLoading(true);
    setError(null);

    try {
      const data = await analyzeEmail(payload);
      setResult(
        data?.model_used
          ? { ...data, model_used: applyFrontendModelMetrics(data.model_used) }
          : data
      );
      setAnalyzedBody(payload.body);
      setAnalysisVersion((v) => v + 1);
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
  }, []);

  const handleAnalyze = useCallback(
    ({ senderName, senderEmail, subject, body }) => {
      const trimmedName = senderName.trim();
      const trimmedEmail = senderEmail.trim();
      const formattedSender =
        trimmedName && trimmedEmail
          ? `${trimmedName} <${trimmedEmail}>`
          : trimmedName || trimmedEmail || '';

      return runAnalysis({
        sender: formattedSender,
        subject: subject.trim(),
        body,
        model: selectedModel,
      });
    },
    [runAnalysis, selectedModel]
  );

  const handleRetry = useCallback(() => {
    if (lastRequestRef.current) {
      runAnalysis(lastRequestRef.current);
    }
  }, [runAnalysis]);

  const handleClearResult = useCallback(() => {
    setResult(null);
    setAnalyzedBody('');
    setError(null);
  }, []);

  const handleSelectModel = useCallback((modelId) => {
    setSelectedModel(modelId);
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-[#0b0f17] text-slate-100">
      {/* Header fixo limpo */}
      <header className="sticky top-0 z-30 h-14 bg-[#0b0f17] border-b border-[#242c3d]">
        <div className="max-w-[1440px] mx-auto h-full px-4 sm:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-7 h-7 rounded-md bg-[#131823] border border-[#242c3d] flex items-center justify-center shrink-0">
              <Shield className="w-4 h-4 text-blue-400" />
            </div>
            <div className="flex items-baseline gap-2.5 min-w-0">
              <h1 className="text-sm font-semibold tracking-tight text-slate-100 shrink-0">
                PhishGuard XAI
              </h1>
              <span className="hidden md:block text-xs text-slate-400 truncate">
                Detecção de Phishing com Transformers, Deep Learning e Explainable AI
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <span className="hidden lg:inline-flex items-center px-2 py-1 rounded-md text-[11px] font-medium bg-[#131823] text-slate-400 border border-[#242c3d]">
              TCC Ciência da Computação
            </span>

            <div
              title="http://127.0.0.1:8000"
              className="inline-flex items-center gap-2 px-2.5 py-1 rounded-md text-xs font-medium bg-[#131823] border border-[#242c3d] text-slate-300"
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendOnline === true
                    ? 'bg-emerald-500'
                    : backendOnline === false
                    ? 'bg-rose-500'
                    : 'bg-slate-500'
                }`}
              />
              <span>
                API FastAPI:{' '}
                <span
                  className={
                    backendOnline === true
                      ? 'text-emerald-400'
                      : backendOnline === false
                      ? 'text-rose-400'
                      : 'text-slate-400'
                  }
                >
                  {backendOnline === true
                    ? 'Online'
                    : backendOnline === false
                    ? 'Offline'
                    : 'Verificando...'}
                </span>
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Conteúdo Principal: 2 Colunas Equilibradas */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {error && (
          <div className="mb-4 px-4 py-3 rounded-lg bg-rose-950/40 border border-rose-500/40 text-rose-200 flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-sm">
              <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>
                <strong className="font-medium">Erro na comunicação com o Back-end:</strong>{' '}
                {error}
              </span>
            </div>
            <button
              type="button"
              onClick={handleRetry}
              disabled={isLoading}
              className="px-3 py-1 rounded-md bg-rose-500/20 hover:bg-rose-500/30 text-xs font-medium border border-rose-500/40 transition-colors shrink-0 disabled:opacity-50"
            >
              Tentar Novamente
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          <div className="lg:col-span-6">
            <EmailSimulator
              selectedModel={selectedModel}
              onSelectModel={handleSelectModel}
              models={models}
              isLoading={isLoading}
              onAnalyze={handleAnalyze}
              onClearResult={handleClearResult}
            />
          </div>

          <div className="lg:col-span-6">
            <ResultDashboard
              result={result}
              analyzedBody={analyzedBody}
              models={models}
              selectedModel={selectedModel}
              onSelectModel={handleSelectModel}
              analysisVersion={analysisVersion}
            />
          </div>
        </div>
      </main>

      <footer className="border-t border-[#242c3d] bg-[#0b0f17] py-3.5 px-6 text-center text-xs text-slate-500">
        Ambiente de Demonstração Prática — Detecção de Phishing com Transformers (DistilBERT / RoBERTa), Deep Learning (BiLSTM / LSTM), Engenharia Social e Explainable AI (XAI)
      </footer>
    </div>
  );
}
