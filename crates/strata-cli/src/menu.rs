//! 5-language modmenu localization with Arabic RTL support (`en`, `tr`, `pt-BR`, `fr`, `ar`).

use serde::{Deserialize, Serialize};

/// Supported modmenu languages (Item 7.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MenuLanguage {
    En,
    Tr,
    PtBr,
    Fr,
    Ar,
}

impl MenuLanguage {
    pub const ALL: [Self; 5] = [Self::En, Self::Tr, Self::PtBr, Self::Fr, Self::Ar];

    /// Parses a BCP-47 / POSIX locale tag (defaults to English).
    pub fn parse(tag: &str) -> Self {
        let lower = tag.trim().to_ascii_lowercase();
        let primary = lower.split(['-', '_']).next().unwrap_or("en");
        match primary {
            "tr" => Self::Tr,
            "pt" => Self::PtBr,
            "fr" => Self::Fr,
            "ar" => Self::Ar,
            _ => Self::En,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("STRATA_MENU_LANG")
            .or_else(|_| std::env::var("STRATA_OVERLAY_LANG"))
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::En)
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Tr => "tr",
            Self::PtBr => "pt-BR",
            Self::Fr => "fr",
            Self::Ar => "ar",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Tr => "Türkçe",
            Self::PtBr => "Português (BR)",
            Self::Fr => "Français",
            Self::Ar => "العربية",
        }
    }

    /// Returns `true` for right-to-left scripts (Arabic).
    pub fn is_rtl(self) -> bool {
        matches!(self, Self::Ar)
    }

    /// Cycles to the next supported language.
    pub fn next(self) -> Self {
        match self {
            Self::En => Self::Tr,
            Self::Tr => Self::PtBr,
            Self::PtBr => Self::Fr,
            Self::Fr => Self::Ar,
            Self::Ar => Self::En,
        }
    }
}

/// Localized modmenu string table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MenuStrings {
    pub title: &'static str,
    pub fps_only: &'static str,
    pub cas_sharpening: &'static str,
    pub frame_generation: &'static str,
    pub frame_cap: &'static str,
    pub language: &'static str,
    pub unsupported: &'static str,
    pub save_and_restart: &'static str,
    pub save_and_quit: &'static str,
    pub on: &'static str,
    pub off: &'static str,
}

impl MenuStrings {
    pub fn for_lang(lang: MenuLanguage) -> Self {
        match lang {
            MenuLanguage::En => Self {
                title: "Strata Mod Menu (F1)",
                fps_only: "FPS-Only HUD",
                cas_sharpening: "CAS Sharpening",
                frame_generation: "Frame Generation",
                frame_cap: "Frame Cap",
                language: "Language",
                unsupported: "Unsupported",
                save_and_restart: "Save & Restart",
                save_and_quit: "Save & Quit",
                on: "ON",
                off: "OFF",
            },
            MenuLanguage::Tr => Self {
                title: "Strata Mod Menüsü (F1)",
                fps_only: "Yalnızca FPS Göstergesi",
                cas_sharpening: "CAS Keskinleştirme",
                frame_generation: "Kare Oluşturma",
                frame_cap: "Kare Sınırı",
                language: "Dil",
                unsupported: "Desteklenmiyor",
                save_and_restart: "Kaydet ve Yeniden Başlat",
                save_and_quit: "Kaydet ve Çık",
                on: "AÇIK",
                off: "KAPALI",
            },
            MenuLanguage::PtBr => Self {
                title: "Menu de Mods Strata (F1)",
                fps_only: "HUD Somente FPS",
                cas_sharpening: "Nitidez CAS",
                frame_generation: "Geração de Quadros",
                frame_cap: "Limite de FPS",
                language: "Idioma",
                unsupported: "Não suportado",
                save_and_restart: "Salvar e Reiniciar",
                save_and_quit: "Salvar e Sair",
                on: "LIGADO",
                off: "DESLIGADO",
            },
            MenuLanguage::Fr => Self {
                title: "Menu Mod Strata (F1)",
                fps_only: "ATH FPS uniquement",
                cas_sharpening: "Netteté CAS",
                frame_generation: "Génération d'images",
                frame_cap: "Limite d'images",
                language: "Langue",
                unsupported: "Non pris en charge",
                save_and_restart: "Enregistrer et redémarrer",
                save_and_quit: "Enregistrer et quitter",
                on: "OUI",
                off: "NON",
            },
            MenuLanguage::Ar => Self {
                title: "قائمة تعديلات Strata (F1)",
                fps_only: "عرض الإطارات فقط",
                cas_sharpening: "حدة CAS",
                frame_generation: "توليد الإطارات",
                frame_cap: "حد الإطارات",
                language: "اللغة",
                unsupported: "غير مدعوم",
                save_and_restart: "حفظ وإعادة التشغيل",
                save_and_quit: "حفظ وخروج",
                on: "تشغيل",
                off: "إيقاف",
            },
        }
    }
}

/// Formats a menu row with Right-to-Left Mark (U+200F) framing when `lang.is_rtl()` is true.
pub fn format_menu_row(lang: MenuLanguage, label: &str, value: &str) -> String {
    if lang.is_rtl() {
        format!("\u{200F}{label}: {value}\u{200F}")
    } else {
        format!("{label}: {value}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_five_languages_and_rtl() {
        assert_eq!(MenuLanguage::parse("en"), MenuLanguage::En);
        assert_eq!(MenuLanguage::parse("tr-TR"), MenuLanguage::Tr);
        assert_eq!(MenuLanguage::parse("pt-BR"), MenuLanguage::PtBr);
        assert_eq!(MenuLanguage::parse("fr_FR"), MenuLanguage::Fr);
        assert_eq!(MenuLanguage::parse("ar-SA"), MenuLanguage::Ar);
        assert!(MenuLanguage::Ar.is_rtl());
        assert!(!MenuLanguage::En.is_rtl());
        assert!(!MenuLanguage::PtBr.is_rtl());
    }

    #[test]
    fn cycles_all_languages_and_formats_rtl_row() {
        let mut lang = MenuLanguage::En;
        for expected in [
            MenuLanguage::Tr,
            MenuLanguage::PtBr,
            MenuLanguage::Fr,
            MenuLanguage::Ar,
            MenuLanguage::En,
        ] {
            lang = lang.next();
            assert_eq!(lang, expected);
        }
        let s = MenuStrings::for_lang(MenuLanguage::Ar);
        let row = format_menu_row(MenuLanguage::Ar, s.fps_only, s.on);
        assert!(row.starts_with('\u{200F}'));
        assert!(row.ends_with('\u{200F}'));
        assert!(row.contains("تشغيل"));
    }
}
