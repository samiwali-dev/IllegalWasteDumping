// Session state: server address, bearer token, signed-in user, and an API client bound to both.
// Web keeps the token in localStorage so a reload stays signed in; native keeps it in memory only
// (no secure storage module is installed), so the app asks to sign in again after a restart.
import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { client, defaultBase } from './api';

export const store = {
  get: (k, d) => { try { return globalThis.localStorage?.getItem(k) ?? d; } catch { return d; } },
  set: (k, v) => { try { v == null ? globalThis.localStorage?.removeItem(k) : globalThis.localStorage?.setItem(k, v); } catch {} },
};

const ROLE_RANK = { viewer: 1, reviewer: 2, admin: 3 };
export const can = (user, role) => !!user && (ROLE_RANK[user.role] || 0) >= ROLE_RANK[role];
// Visitors who have not signed in browse as a guest: every page opens, nothing can be changed
// (role 'guest' ranks below viewer), and whatever the server refuses shows as its own error.
export const GUEST = Object.freeze({ username: 'guest', display_name: null, role: 'guest', guest: true });

const AuthContext = createContext(null);
export const useAuth = () => useContext(AuthContext);

export function AuthProvider({ children }) {
  const [base, setBaseState] = useState(() => store.get('ww.base', null) || defaultBase());
  const [token, setToken] = useState(() => store.get('ww.token', null));
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(true);
  const [health, setHealth] = useState(null);
  const [loginOpen, setLoginOpen] = useState(false);

  const signOutLocal = useCallback(() => { store.set('ww.token', null); setToken(null); setUser(null); }, []);
  const api = useMemo(() => client(base, token, signOutLocal), [base, token, signOutLocal]);

  const refreshHealth = useCallback(async () => {
    try { const h = await client(base).health(); setHealth(h); return h; } catch { setHealth(null); return null; }
  }, [base]);

  // Poll every 15 s while connected, every 3 s while not (so a server restart is noticed quickly).
  useEffect(() => {
    let timer, live = true;
    const tick = async () => { const h = await refreshHealth(); if (live) timer = setTimeout(tick, h ? 15000 : 3000); };
    tick();
    return () => { live = false; clearTimeout(timer); };
  }, [refreshHealth]);
  useEffect(() => {
    // Always ask: without a token the server still answers for requests made on this computer
    // (local no-login); elsewhere it answers 401 and the sign-in screen shows.
    let live = true;
    setChecking(true);
    api.me().then(u => live && setUser(u))
      .catch(() => live && (token ? signOutLocal() : setUser(null)))
      .finally(() => live && setChecking(false));
    return () => { live = false; };
  }, [token, base]);

  const login = async (username, password) => {
    const r = await client(base).login(username, password);
    store.set('ww.token', r.token);
    setToken(r.token);
    setUser(r.user);
    setLoginOpen(false);
    return r.user;
  };
  const logout = async () => { try { await api.logout(); } catch {} signOutLocal(); };
  const setBase = b => { store.set('ww.base', b); setBaseState(b); };

  const value = { base, setBase, token, user: user || GUEST, signedIn: !!user, setUser, loginOpen, setLoginOpen, api, login, logout, checking, health, refreshHealth, can: role => can(user || GUEST, role) };
  return React.createElement(AuthContext.Provider, { value }, children);
}
