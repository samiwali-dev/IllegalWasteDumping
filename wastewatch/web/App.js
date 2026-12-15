// WasteWatch app shell (web, iOS, Android from one codebase): sign-in gate, navigation (a floating pill
// bar with the four sections and a second row with the section's pages; a menu sheet on phones),
// theme (light / dark / system), language (Arabic RTL / English).
import React, { useEffect, useState } from 'react';
import { I18nManager, Platform, Pressable, SafeAreaView, ScrollView, View, useColorScheme, useWindowDimensions } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { AuthProvider, store, useAuth } from './src/auth';
import { LangProvider, makeT } from './src/i18n';
import { FONT, T, THEMES, ThemeContext, useTheme } from './src/ui';
import AnalyticsScreen from './src/screens/AnalyticsScreen';
import AnalyzeScreen from './src/screens/AnalyzeScreen';
import DatasetsScreen from './src/screens/DatasetsScreen';
import HomeScreen from './src/screens/HomeScreen';
import IncidentsScreen from './src/screens/IncidentsScreen';
import LabScreen from './src/screens/LabScreen';
import LiveScreen from './src/screens/LiveScreen';
import LoginScreen from './src/screens/LoginScreen';
import ModelsScreen from './src/screens/ModelsScreen';
import ReportsScreen from './src/screens/ReportsScreen';
import SettingsScreen from './src/screens/SettingsScreen';
import WasteScreen from './src/screens/WasteScreen';

// [id, label key, screen]; grouped for the sidebar.
const GROUPS = [
  ['navGroupOperate', [['home', 'navHome', HomeScreen], ['analyze', 'navAnalyze', AnalyzeScreen], ['live', 'navLive', LiveScreen], ['incidents', 'navIncidents', IncidentsScreen], ['waste', 'navWaste', WasteScreen]]],
  ['navGroupInsight', [['analytics', 'navAnalytics', AnalyticsScreen], ['reports', 'navReports', ReportsScreen]]],
  ['navGroupAI', [['models', 'navModels', ModelsScreen], ['lab', 'navLab', LabScreen], ['datasets', 'navDatasets', DatasetsScreen]]],
  ['navGroupContext', [['settings', 'navSettings', SettingsScreen]]],
];
const PAGES = GROUPS.flatMap(([, pages]) => pages);

export default function App() {
  const [lang, setLang] = useState(() => store.get('ww.lang', 'ar'));
  const [themeMode, setThemeMode] = useState(() => store.get('ww.theme', 'system'));
  const system = useColorScheme();
  const theme = THEMES[themeMode === 'system' ? (system === 'dark' ? 'dark' : 'light') : themeMode];
  const t = makeT(lang);

  useEffect(() => {
    store.set('ww.lang', lang);
    if (Platform.OS === 'web' && typeof document !== 'undefined') {
      document.documentElement.lang = lang;
      document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
      document.title = `${t('brand')} · ${t('brandSub')}`;
    } else {
      I18nManager.allowRTL(true);   // native RTL layout follows the device; text direction follows the language
    }
  }, [lang]);
  useEffect(() => { store.set('ww.theme', themeMode); }, [themeMode]);

  return (
    <ThemeContext.Provider value={theme}>
      <LangProvider lang={lang}>
        <AuthProvider>
          <Shell lang={lang} setLang={setLang} themeMode={themeMode} setThemeMode={setThemeMode} />
        </AuthProvider>
      </LangProvider>
    </ThemeContext.Provider>
  );
}

// Web stylesheet: dot-grid canvas, focus ring, and the pointer-following border light on cards
// (a card is [data-glow]; one listener sets --mx/--my on the card under the pointer).
function webCss(c) {
  return `html,body,#root{margin:0;min-height:100%;background:${c.bg};font-family:${FONT}}*{box-sizing:border-box}` +
    `body{background-image:radial-gradient(${c.dot} 1px,transparent 1px);background-size:22px 22px;background-attachment:fixed}` +
    `[role=button]:focus-visible,[role=tab]:focus-visible,[role=radio]:focus-visible,input:focus-visible,textarea:focus-visible{outline:2px solid ${c.focus};outline-offset:2px}` +
    `::selection{background:${c.brandSoft}}` +
    `[data-head]{background:linear-gradient(${c.bg} 72%,${c.bg}00)}` +
    `[data-bar]{background-image:linear-gradient(${c.bar},${c.barEnd});backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}` +
    `[data-glow]{background:linear-gradient(${c.card},${c.card}) padding-box,radial-gradient(260px circle at var(--mx,-400px) var(--my,-400px),${c.glowA},${c.glowB} 35%,${c.line} 70%) border-box!important;border-color:transparent!important}` +
    `@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}`;
}
let glowBound = false;
function bindGlow() {
  if (glowBound || Platform.OS !== 'web' || typeof document === 'undefined') return;
  glowBound = true;
  let last = null;
  document.addEventListener('pointermove', e => {
    const el = e.target?.closest?.('[data-glow]');
    if (last && last !== el) { last.style.removeProperty('--mx'); last.style.removeProperty('--my'); }
    last = el;
    if (!el) return;
    const r = el.getBoundingClientRect();
    el.style.setProperty('--mx', `${e.clientX - r.left}px`);
    el.style.setProperty('--my', `${e.clientY - r.top}px`);
  }, { passive: true });
}

function Shell({ lang, setLang, themeMode, setThemeMode }) {
  const c = useTheme();
  const t = makeT(lang);
  const { user, checking, health, logout, loginOpen, setLoginOpen } = useAuth();
  const { width } = useWindowDimensions();
  const wide = width >= 900;
  const [route, setRoute] = useState({ page: 'home', params: null });
  const [menuOpen, setMenuOpen] = useState(false);
  const go = (page, params = null) => { setRoute({ page, params }); setMenuOpen(false); };
  useEffect(bindGlow, []);

  const css = Platform.OS === 'web' ? React.createElement('style', null, webCss(c)) : null;
  const toggleTheme = () => setThemeMode(c.mode === 'dark' ? 'light' : 'dark');

  if (checking) return <View style={{ flex: 1, backgroundColor: c.bg }}>{css}</View>;
  if (user.guest && loginOpen) {
    return (
      <SafeAreaView style={{ flex: 1, backgroundColor: Platform.OS === 'web' ? 'transparent' : c.bg }}>
        {css}<StatusBar style={c.mode === 'dark' ? 'light' : 'dark'} />
        <ScrollView contentContainerStyle={{ flexGrow: 1 }}>
          <View style={{ position: 'absolute', top: 16, end: 16, zIndex: 2, flexDirection: 'row', gap: 8 }}>
            <LangButton lang={lang} setLang={setLang} t={t} />
            <ThemeButton c={c} onPress={toggleTheme} t={t} />
          </View>
          <LoginScreen onCancel={() => setLoginOpen(false)} />
        </ScrollView>
      </SafeAreaView>
    );
  }

  const Screen = (PAGES.find(p => p[0] === route.page) || PAGES[0])[2];
  const group = GROUPS.find(([, pages]) => pages.some(p => p[0] === route.page)) || GROUPS[0];
  const status = (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }} accessibilityLabel={health ? t('connected') : t('notConnected')}>
      <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: health ? c.ok : c.danger }} />
      {wide ? <T size={12} tone="muted">{health ? t('connected') : t('notConnected')}</T> : null}
    </View>
  );
  const pill = (selected, onPress, label, key, role = 'tab') => (
    <Pressable key={key} accessibilityRole={role} accessibilityState={{ selected }} onPress={onPress}
      style={({ hovered }) => [{ paddingHorizontal: 14, paddingVertical: 9, borderRadius: 12 },
        selected && { backgroundColor: c.mode === 'dark' ? 'rgba(255,255,255,0.07)' : 'rgba(15,20,18,0.06)' },
        hovered && !selected && { backgroundColor: c.soft }]}>
      <T size={13.5} weight={selected ? '700' : '500'} tone={selected ? 'text' : 'muted'}>{label}</T>
    </Pressable>
  );
  const groupNav = GROUPS.map(([g, pages]) => pill(group[0] === g, () => go(pages[0][0]), t(g), g));
  const pageNav = group[1].map(([id, key]) => pill(route.page === id, () => go(id), t(key), id));
  const tools = (
    <View style={{ flexDirection: 'row', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
      <LangButton lang={lang} setLang={setLang} t={t} />
      {user.guest ? <SmallButton onPress={() => setLoginOpen(true)} label={t('signIn')} />
        : user.local ? null : <SmallButton onPress={logout} label={t('signOut')} />}
      <ThemeButton c={c} onPress={toggleTheme} t={t} />
    </View>
  );
  const barStyle = {
    flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 14, paddingVertical: 8, borderRadius: 24,
    borderWidth: 1, borderColor: c.line, backgroundColor: c.bar,
  };

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: Platform.OS === 'web' ? 'transparent' : c.bg }}>
      {css}<StatusBar style={c.mode === 'dark' ? 'light' : 'dark'} />
      <ScrollView style={{ flex: 1 }} contentContainerStyle={{ flexGrow: 1 }} stickyHeaderIndices={[0]}>
        <View dataSet={{ head: '1' }} style={{ paddingHorizontal: width < 600 ? 10 : 24, paddingTop: 14, paddingBottom: 14 }}>
          <View dataSet={{ bar: '1' }} style={[barStyle, { width: '100%', maxWidth: 1200, alignSelf: 'center' }]}>
            <Brand t={t} compact={!wide} />
            {wide ? <View style={{ width: 1, height: 22, backgroundColor: c.line, marginHorizontal: 4 }} /> : null}
            {wide ? <View style={{ flexDirection: 'row', gap: 2, flexShrink: 1, flexWrap: 'wrap' }}>{groupNav}</View> : null}
            <View style={{ flex: 1 }} />
            {status}
            {wide ? tools : <SmallButton onPress={() => setMenuOpen(o => !o)} label={menuOpen ? '✕' : `☰ ${t('menu')}`} />}
          </View>
          {!wide && menuOpen ? (
            <View dataSet={{ bar: '1' }} style={[barStyle, { flexDirection: 'column', alignItems: 'stretch', marginTop: 8, padding: 14, gap: 12 }]}>
              {GROUPS.map(([g, pages]) => (
                <View key={g} style={{ gap: 4 }}>
                  <T size={11} weight="600" tone="faint" style={{ letterSpacing: 2, textTransform: 'uppercase', paddingHorizontal: 6 }}>{t(g)}</T>
                  <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 2 }}>{pages.map(([id, key]) => pill(route.page === id, () => go(id), t(key), id))}</View>
                </View>
              ))}
              <T size={12} tone="muted">{`${user.guest ? t('guestName') : user.display_name || user.username} · ${t(`role_${user.role}`)}`}</T>
              {tools}
            </View>
          ) : null}
          {wide ? (
            <View style={{ flexDirection: 'row', justifyContent: 'center', marginTop: 10 }}>
              <View dataSet={{ bar: '1' }} style={[barStyle, { paddingVertical: 5, paddingHorizontal: 6, borderRadius: 18, gap: 2, flexWrap: 'wrap', justifyContent: 'center' }]}>{pageNav}</View>
            </View>
          ) : null}
        </View>
        <View style={{ width: '100%', maxWidth: 1200, alignSelf: 'center', paddingHorizontal: width < 600 ? 14 : 24, paddingTop: 8, paddingBottom: 48, flexGrow: 1 }}>
          <Screen key={route.page} go={go} params={route.params} themeMode={themeMode} setThemeMode={setThemeMode} />
        </View>
        <View style={{ alignItems: 'center', paddingHorizontal: 18, paddingVertical: 22, gap: 4 }}>
          <T size={12} tone="faint" style={{ textAlign: 'center' }}>{t('footer')}</T>
          <T size={11.5} tone="faint">{`${user.guest ? t('guestName') : user.display_name || user.username} · ${t(`role_${user.role}`)}${user.local ? ` · ${t('localNoLogin')}` : ''}`}</T>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

function Brand({ t, compact }) {
  const c = useTheme();
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
      <View style={{ width: 32, height: 32, borderRadius: 10, backgroundColor: c.primary, alignItems: 'center', justifyContent: 'center' }}>
        <View style={{ width: 12, height: 12, borderRadius: 6, borderWidth: 2.5, borderColor: c.onPrimary }} />
      </View>
      {!compact ? <T size={15} weight="700">{t('brand')}</T> : null}
    </View>
  );
}

function SmallButton({ onPress, label }) {
  const c = useTheme();
  return (
    <Pressable accessibilityRole="button" onPress={onPress} style={({ hovered }) => [{ borderWidth: 1, borderColor: c.line, borderRadius: 11, paddingHorizontal: 11, paddingVertical: 7 }, hovered && { backgroundColor: c.soft }]}>
      <T size={12.5} weight="600">{label}</T>
    </Pressable>
  );
}

// Solid square button like the reference's theme toggle; a sun/moon glyph shows the mode it switches to.
function ThemeButton({ c, onPress, t }) {
  return (
    <Pressable accessibilityRole="button" accessibilityLabel={c.mode === 'dark' ? t('themeLight') : t('themeDark')} onPress={onPress}
      style={({ hovered }) => [{ width: 36, height: 36, borderRadius: 11, backgroundColor: c.primary, alignItems: 'center', justifyContent: 'center' }, hovered && { opacity: 0.88 }]}>
      <T size={16} tone={c.onPrimary} style={{ lineHeight: 20 }}>{c.mode === 'dark' ? '☀' : '☾'}</T>
    </Pressable>
  );
}

function LangButton({ lang, setLang, t }) {
  return <SmallButton onPress={() => setLang(lang === 'ar' ? 'en' : 'ar')} label={t('switchLang')} />;
}
