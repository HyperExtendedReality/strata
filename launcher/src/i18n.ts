import ar from './locales/ar.json';
import de from './locales/de.json';
import en from './locales/en.json';
import es from './locales/es.json';
import fr from './locales/fr.json';
import it from './locales/it.json';
import ptBR from './locales/pt-BR.json';
import tr from './locales/tr.json';

export type LocaleCode = 'en' | 'de' | 'es' | 'fr' | 'it' | 'pt-BR' | 'tr' | 'ar';

export const SUPPORTED_LOCALES: readonly LocaleCode[] = [
  'en',
  'de',
  'es',
  'fr',
  'it',
  'pt-BR',
  'tr',
  'ar',
] as const;

export const RTL_LOCALES: ReadonlySet<LocaleCode> = new Set<LocaleCode>(['ar']);

const CATALOGS: Record<LocaleCode, Record<string, string>> = {
  en,
  de,
  es,
  fr,
  it,
  'pt-BR': ptBR,
  tr,
  ar,
};

let currentLocale: LocaleCode = 'en';

export function isRtlLocale(locale: LocaleCode): boolean {
  return RTL_LOCALES.has(locale);
}

export function applyLocaleDirection(locale: LocaleCode): void {
  if (typeof document !== 'undefined' && document.documentElement) {
    document.documentElement.lang = locale;
    document.documentElement.dir = isRtlLocale(locale) ? 'rtl' : 'ltr';
  }
}

export function detectSystemLocale(): LocaleCode {
  const nav = typeof navigator !== 'undefined' ? navigator.language : 'en';
  if (nav.toLowerCase().startsWith('pt')) return 'pt-BR';
  const short = nav.slice(0, 2).toLowerCase();
  if (
    short === 'de' ||
    short === 'es' ||
    short === 'fr' ||
    short === 'it' ||
    short === 'tr' ||
    short === 'ar'
  ) {
    return short;
  }
  return 'en';
}

export function setLocale(locale: LocaleCode): void {
  currentLocale = locale in CATALOGS ? locale : 'en';
  applyLocaleDirection(currentLocale);
}

export function getLocale(): LocaleCode {
  return currentLocale;
}

export function t(key: string): string {
  return CATALOGS[currentLocale]?.[key] ?? CATALOGS.en[key] ?? key;
}
