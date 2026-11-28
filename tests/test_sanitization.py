"""Unit tests for Franco-Arabic data sanitization."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.sanitization import (
    clean_arabic,
    clean_franco,
    sanitize_dataframe,
    validate_pair,
)



def test_clean_franco_removes_foreign_scripts():
    # Chinese, Japanese, Korean, Cyrillic, Emojis
    dirty = "El Atlantic nashret (漫画) [口號] wel hya kelma yabaneya 🌟 Русский"
    cleaned = clean_franco(dirty)
    assert "漫画" not in cleaned
    assert "口號" not in cleaned
    assert "🌟" not in cleaned
    assert "Русский" not in cleaned
    assert "El Atlantic nashret" in cleaned
    assert "wel hya kelma yabaneya" in cleaned


def test_clean_franco_removes_stray_arabic():
    dirty = "felدرس dah، eltalaba hayest5admolna terkizat mokhtalafa"
    cleaned = clean_franco(dirty)
    assert "درس" not in cleaned
    assert "fel dah" in cleaned
    assert "eltalaba hayest5admolna" in cleaned


def test_clean_franco_preserves_arabizi_numerals():
    text = "ana 3ayz aroo7 el gam3a sa3a 7:30 fe el-shar3 w ma3aya 25 geneh"
    cleaned = clean_franco(text)
    assert "3ayz" in cleaned
    assert "aroo7" in cleaned
    assert "gam3a" in cleaned
    assert "7:30" in cleaned
    assert "25 geneh" in cleaned


def test_clean_franco_preserves_repeated_characters():
    text = "yaaaaa rab mesh ma32oooool kbeeeer"
    cleaned = clean_franco(text)
    assert cleaned == "yaaaaa rab mesh ma32oooool kbeeeer"


def test_clean_franco_punctuation_and_unicode_mapping():
    text = "enta 3amel eh؟ tamem، kollo tamam! “ahlan” «salam»"
    cleaned = clean_franco(text)
    assert "?" in cleaned
    assert "," in cleaned
    assert "؟" not in cleaned
    assert "،" not in cleaned
    assert '"ahlan"' in cleaned


def test_clean_arabic_preserves_hamzas():
    text = "أنا أروح مع أخي إلى الإسكندرية في المساء، شيء رائع وسؤال ومؤمن"
    cleaned = clean_arabic(text)
    assert "أنا" in cleaned
    assert "أروح" in cleaned
    assert "أخي" in cleaned
    assert "الإسكندرية" in cleaned
    assert "شيء" in cleaned
    assert "سؤال" in cleaned
    assert "مؤمن" in cleaned


def test_clean_arabic_preserves_repetitions():
    text = "يااااااااه، ياهووووو ده حلو أوي"
    cleaned = clean_arabic(text)
    assert "يااااااااه" in cleaned
    assert "ياهووووو" in cleaned


def test_clean_arabic_strips_tatweel():
    text = "الـــقـــاهـــرة"
    cleaned = clean_arabic(text, strip_tatweel=True)
    assert cleaned == "القاهرة"


def test_clean_arabic_removes_foreign_scripts():
    # Chinese, Japanese, Korean, Cyrillic, Latin/English, Emojis, Zero-width
    dirty = "القاهرة (漫画) [口號] wel hya kelma yabaneya 🌟 Русский ده عربي 😊\u200b\u200e"
    cleaned = clean_arabic(dirty)
    assert "漫画" not in cleaned
    assert "口號" not in cleaned
    assert "🌟" not in cleaned
    assert "😊" not in cleaned
    assert "Русский" not in cleaned
    assert "wel" not in cleaned
    assert "kelma" not in cleaned
    assert "\u200b" not in cleaned
    assert "\u200e" not in cleaned
    assert "القاهرة" in cleaned
    assert "ده عربي" in cleaned


def test_clean_arabic_preserves_loan_letters_and_digits():
    text = "ڤيديو چامعة پاتريوت گرام بسعر 25 جنيه أو ٢٥ جنيه"
    cleaned = clean_arabic(text)
    assert "ڤيديو" in cleaned
    assert "چامعة" in cleaned
    assert "پاتريوت" in cleaned
    assert "گرام" in cleaned
    assert "25" in cleaned
    assert "٢٥" in cleaned


def test_clean_arabic_preserves_persian_variants():
    # ی (U+06CC), ک (U+06A9), ٫ (U+066B) preserved verbatim to protect CER
    text = "علی کمال بسعر 25٫5 جنيه"
    cleaned = clean_arabic(text)
    assert "علی" in cleaned
    assert "کمال" in cleaned
    assert "25٫5" in cleaned


def test_clean_arabic_removes_urls_when_requested():
    text = "تابعنا على الموقع https://example.com/news أو www.site.org وشكراً"
    cleaned = clean_arabic(text, strip_urls=True)
    assert "https" not in cleaned
    assert "example.com" not in cleaned
    assert "www.site.org" not in cleaned
    assert "تابعنا على الموقع" in cleaned
    assert "وشكراً" in cleaned


def test_clean_franco_preserves_team_french_letters():
    # French and academic transliteration letters supported by team vocab
    text = "cafe deja garcon noor el-din"
    french_text = "café déjà garçon āyatullah"
    cleaned = clean_franco(french_text)
    assert "café" in cleaned
    assert "déjà" in cleaned
    assert "garçon" in cleaned
    assert "āyatullah" in cleaned


def test_clean_arabic_preserves_team_extra_characters():
    # Loan letters (ژ, ڨ), Persian (ھ), presentation forms (ﻻ), honorific (ﷺ)
    text = "محمد ﷺ في باريس مع ژوليت و ڨيديو ﻻ إله إلا الله و ھل"
    cleaned = clean_arabic(text)
    assert "ﷺ" in cleaned
    assert "ژوليت" in cleaned
    assert "ڨيديو" in cleaned
    assert "ﻻ" in cleaned
    assert "ھل" in cleaned


def test_validate_pair():
    # Valid pair
    is_valid, reason = validate_pair("ana 3ayz aroo7", "ana 3ayz aroo7", "أنا عايز أروح")
    assert is_valid
    assert reason == "valid"

    # Heavily stripped pair (e.g. originally pure Arabic in Franco column)
    pure_arabic_in_franco = "لورا إنجالز ويلدر: قصص حياة بنت رائدة"
    cleaned_f = clean_franco(pure_arabic_in_franco)
    is_valid, reason = validate_pair(
        pure_arabic_in_franco, cleaned_f, "لورا إنجالز ويلدر"
    )
    assert not is_valid
    assert "franco" in reason or "stripped" in reason

    # Pair where Egyptian side has no Arabic letters (e.g. pure English/symbols)
    is_valid, reason = validate_pair("hello world", "hello world", "hello world")
    assert not is_valid
    assert "egyptian" in reason


def test_sanitize_dataframe():
    df = pd.DataFrame({
        "Franco": [
            "ana 3ayz aroo7 (漫画)",
            "لورا إنجالز ويلدر",  # corrupted
            "yaaaa rab!",
        ],
        "Egyptian": [
            "أنا عايز أروح 😊 (漫画)",
            "لورا إنجالز ويلدر",
            "ياااا رب!",
        ],
    })

    # Test without dropping
    cleaned_df, stats = sanitize_dataframe(df, filter_invalid=False)
    assert len(cleaned_df) == 3
    assert "漫画" not in cleaned_df.iloc[0]["Franco"]
    assert "漫画" not in cleaned_df.iloc[0]["Egyptian"]
    assert "😊" not in cleaned_df.iloc[0]["Egyptian"]

    # Test with dropping invalid
    cleaned_filtered_df, stats_filtered = sanitize_dataframe(df, filter_invalid=True)
    assert len(cleaned_filtered_df) == 2
    assert stats_filtered["dropped_rows"] == 1


if __name__ == "__main__":
    tests = [
        test_clean_franco_removes_foreign_scripts,
        test_clean_franco_removes_stray_arabic,
        test_clean_franco_preserves_arabizi_numerals,
        test_clean_franco_preserves_repeated_characters,
        test_clean_franco_punctuation_and_unicode_mapping,
        test_clean_arabic_preserves_hamzas,
        test_clean_arabic_preserves_repetitions,
        test_clean_arabic_strips_tatweel,
        test_clean_arabic_removes_foreign_scripts,
        test_clean_arabic_preserves_loan_letters_and_digits,
        test_clean_arabic_preserves_persian_variants,
        test_clean_arabic_removes_urls_when_requested,
        test_clean_franco_preserves_team_french_letters,
        test_clean_arabic_preserves_team_extra_characters,
        test_validate_pair,
        test_sanitize_dataframe,
    ]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\nAll {len(tests)} tests passed successfully!")
