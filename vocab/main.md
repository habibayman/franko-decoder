It's 173 because the vocabulary keeps every character that appears at least 20 times in the 8.9M training segments, and the Franco side contains far more than the 26 letters and 10 digits. The 173 characters fall into these groups:

group    count    characters
Basic Latin letters    26    a–z (lowercase only, because normalization lowercases)
Digits    10    0–9 (2, 3, 5, 6, 7, 8 and 9 double as Franco letters)
ASCII punctuation and symbols    32    - , . ' " : ? ) ( ! ; | % / _ [ ] * = + > # & $ ~ ^ < @ \ `` `` } {`
Space    1    the space (no newline, because segments are split at line breaks)
Accented and special Latin letters    64    ā é ī ö ṭ ḥ ü á ʾ ṣ ḍ ʿ ū ó š ñ è í ǧ ä à ō ẓ ø ç ô ġ å ú ḫ ï ḵ č ṯ ḏ ß ë ã î æ ē ł ʔ ḳ ć ń ý ž ˈ â ð ş ə ɡ ă ê đ ı ś ɣ ḡ ż þ ę
Typographic symbols    40    ’ • — ” “ – × · » ′ → ± ‘ ∠ § ↑ ⁄ › « ÷ √ † − £ ⋅ ⇒ ≥ ← ≤ ¨ ¶ ≈ € 】 ↓ ∞ 【 ≠ ¢ ¿
So the core Franco set is only 69 characters. The other 104 come from two places:

Names and quoted words: names in their original spelling (é, ñ, ö, ß, ł) and academic Arabic transliteration in citations (ā, ṭ, ḥ, ʿ, ʾ, ǧ, ḫ).
Typography from the source text: curly quotes, dashes, arrows, maths symbols and currency signs.
There are no Arabic letters, because pairs with Arabic in the Franco column were dropped.

These extra characters are allowed in the test input: the TA said it would contain English and French letters, digits and punctuation, which covers é and ç. There's no real need to shrink the vocabulary, since 177 symbols cost almost nothing in the model.

One possible tweak: map look-alike characters to one form on the Franco side only, for example ’ ‘ → ', “ ” → " and – — − → -. That would give rare variants more training signal. It's optional and affects only the input side, so it doesn't break any team rule.


The output has 169 characters plus the same 4 special tokens, which makes 173:

group    count    characters
Arabic letters    36    ا ل ي م ن و ت ر ب ع ة د ك ف س ه ق ح أ ج ش ص ط خ إ ز ض ى غ ث ئ ء ظ ذ ؤ آ
Arabic punctuation and extra letters    26    see the breakdown below
ASCII punctuation    32    . " - : ) ( ! | % / , _ ' [ ] * = + > # ~ < ^ $ ; @ & \ ? } {`
Western digits    10    0–9
Arabic-Indic digits    10    ٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩
Typographic symbols    51    • — × – · » ” “ … → ± « ² § ∠ ↑ › ½ ÷ ¹ ’ − √ † £ ⋅ ⇒ ≤ ≥ ← ³ ¨ ¶ ¼ ¾ ′ ‘ € ≈ 】 【 ↓ ∞ ⁄ ″ ¢ ‑ ≠ ¿ ∙ ∫
Latin letters    3    ˈ Ø Å (27–39 occurrences each, essentially noise)
Space    1    
The core is the 36 Arabic letters, and all the team rules show up in it:

Every hamza form is kept (أ إ آ ء ؤ ئ).
ة, ه, ى and ي stay distinct.
Tatweel and tashkeel are gone because we strip them.
There are no a–z letters, because we drop pairs with Latin letters in the target.
The 26 "other Arabic" characters break down as:

Arabic punctuation: ، ؟ ؛, plus ٪ (percent sign) and ٫ (decimal separator).
Letters used for foreign sounds: ڤ چ پ گ ژ ڨ.
Persian/Urdu look-alikes: ی ک ھ, which look like ي ك ه but are different codes.
Arabic presentation forms: ﻻ ﻟ ﺎ ﻴ ﭬ ﭭ. These are display versions of ordinary letters, left over from copied PDFs.
Quranic and religious marks: ﷺ and ٱ, plus 4 small Quranic signs (U+06D6, U+06D7, U+06DA, U+06E1) that my tashkeel filter doesn't cover.