const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

/**
 * Envia os dados do e-mail (Remetente, Assunto, Corpo e Modelo selecionado)
 * via requisição POST para o endpoint de inferência e XAI do back-end Python.
 */
export async function analyzeEmail({ sender, subject, body, model = 'distilbert' }) {
  const response = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      sender,
      subject,
      body,
      model,
    }),
  });

  if (!response.ok) {
    let errorDetail = `Erro HTTP ${response.status}`;
    try {
      const errData = await response.json();
      if (errData.detail) {
        errorDetail = typeof errData.detail === 'string'
          ? errData.detail
          : JSON.stringify(errData.detail);
      }
    } catch {
      // ignora erro de parse
    }
    throw new Error(errorDetail);
  }

  return response.json();
}

export async function fetchAvailableModels() {
  const response = await fetch(`${API_BASE_URL}/api/models`);
  if (!response.ok) {
    throw new Error('Falha ao carregar lista de modelos do servidor.');
  }
  return response.json();
}

export async function checkBackendHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);
  if (!response.ok) {
    throw new Error('Servidor back-end offline.');
  }
  return response.json();
}

