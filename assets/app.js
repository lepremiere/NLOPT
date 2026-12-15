/* Nonlinear Optimization Exam Prep Site — Shared Helpers (file:// safe) */
(function () {
  'use strict';

  var KATEX_OPTIONS = {
    delimiters: [
      { left: '$$', right: '$$', display: true },
      { left: '$', right: '$', display: false }
    ],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
    throwOnError: false
  };

  function renderMath(root) {
    if (typeof window.renderMathInElement !== 'function') return;
    window.renderMathInElement(root || document.body, KATEX_OPTIONS);
  }

  function covClass(cov) {
    if (cov === 'Drilled') return 'badge-drilled';
    if (cov === 'Upcoming') return 'badge-upcoming';
    if (cov === 'Skipped in Part 1') return 'badge-skipped';
    return 'badge-skipped';
  }

  function storageGet(key, fallback) {
    try {
      var raw = window.localStorage.getItem(key);
      if (raw === null || raw === undefined) return fallback;
      try {
        return JSON.parse(raw);
      } catch (_) {
        return raw;
      }
    } catch (_) {
      return fallback;
    }
  }

  function storageSet(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
      return true;
    } catch (_) {
      return false;
    }
  }

  window.NLOPT_APP = {
    KATEX_OPTIONS: KATEX_OPTIONS,
    renderMath: renderMath,
    covClass: covClass,
    storageGet: storageGet,
    storageSet: storageSet
  };

  var didAutoRender = false;
  function tryInitialMathRender() {
    if (didAutoRender) return;
    if (typeof window.renderMathInElement !== 'function') return;
    if (!document.body) return;
    didAutoRender = true;
    renderMath(document.body);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', tryInitialMathRender);
  } else {
    tryInitialMathRender();
  }
  window.addEventListener('load', tryInitialMathRender);
})();
