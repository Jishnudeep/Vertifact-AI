const BASE_URL =
  (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_BASE_URL) ||
  '';

export class ApiError extends Error {
  constructor({ status, code = null, detail = null, retryAfterS = null, message, suggestedClaim = null, sourceDomain = null }) {
    super(message || detail || `API Error: ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail;
    this.retryAfterS = retryAfterS;
    this.suggestedClaim = suggestedClaim;
    this.sourceDomain = sourceDomain;
  }
}

async function request(path, options = {}) {
  const url = `${BASE_URL}${path}`;
  let response;

  try {
    response = await fetch(url, {
      ...options,
      // Multipart bodies set their own Content-Type (with the boundary).
      headers: {
        ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
        ...(options.headers || {}),
      },
    });
  } catch (err) {
    throw new ApiError({
      status: 0,
      code: null,
      detail: err.message,
      retryAfterS: null,
      message: err.message,
    });
  }

  if (!response.ok) {
    let data = null;
    try {
      data = await response.json();
    } catch {
      // non-JSON body
    }

    const status = response.status;
    const headerRetry = response.headers?.get?.('Retry-After');
    let retryAfterS = headerRetry ? parseInt(headerRetry, 10) : null;
    if (status === 429 && retryAfterS === null) {
      retryAfterS = 60;
    }

    const code = data?.code || null;
    const detail = data?.detail || data?.error || null;
    const suggestedClaim = data?.suggested_claim || null;
    const sourceDomain = data?.source_domain || null;

    throw new ApiError({
      status,
      code,
      detail,
      retryAfterS,
      message: detail || `HTTP ${status}`,
      suggestedClaim,
      sourceDomain,
    });
  }

  return await response.json();
}

/**
 * Verify a claim through the main verification endpoint.
 * @param {string} input - Claim text
 * @param {string} [inputType="text"] - Type of input
 * @returns {Promise<object>} VerifyResponse
 */
export async function verifyClaim(input, inputType = 'text') {
  return request('/api/verify', {
    method: 'POST',
    body: JSON.stringify({ input, input_type: inputType }),
  });
}

/**
 * Verify a screenshot: the server reads its text (OCR, in memory) and checks that text.
 * @param {File} file - PNG or JPEG, at most 5 MB
 * @returns {Promise<object>} ImageVerifyResponse
 */
export async function verifyImage(file) {
  const body = new FormData();
  body.append('image', file);
  return request('/api/verify/image', { method: 'POST', body });
}

/**
 * Retrieve a stored verification result by result ID or claim ID.
 * @param {string} id - UUID
 * @returns {Promise<object>} VerifyResponse
 */
export async function getResult(id) {
  return request(`/api/results/${id}`, {
    method: 'GET',
  });
}

/**
 * Retrieve recent featured results for the landing feed.
 * @param {number} [limit=10]
 * @returns {Promise<Array<object>>} RecentResultModel[]
 */
export async function getRecent(limit = 10) {
  return request(`/api/results/recent?limit=${encodeURIComponent(limit)}`, {
    method: 'GET',
  });
}
