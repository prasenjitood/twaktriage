# TwakTriage (ত্বক ট্রায়াজ)

A small web app that runs entirely in the browser.

1. The user gives a photo of a skin lesion and answers 8 short questions.
2. The app shows a **list of possible conditions** and a **next step**: likely harmless / see a doctor / see a specialist soon.

It is a research and education demo, **not a diagnosis**.

The model (MobileNetV3-Large or EfficientNet-B2, whichever did better on validation) is trained on PAD-UFES-20. The photo and answers never leave the device.

---

## ফোল্ডারের ফাইল

| ফাইল | কাজ |
|---|---|
| `index.html` | মূল app |
| `twaktriage.js` | ছবি প্রস্তুত করা, প্রশ্নের উত্তর encode করা, মডেল চালানো, triage |
| `test.html` | self-check: ৬টা নমুনা ছবিতে browser-এর ফল আর Kaggle-এর ফল মিলিয়ে দেখে |
| `model/` | **Kaggle notebook থেকে আসবে** (নিচে দেখো) |

## ১. মডেলের ফাইল বানানো (Kaggle)

> এই zip-এ Thesis_18.2-এর চূড়ান্ত model (`model/` ফোল্ডার) আগে থেকেই আছে। নিচের ধাপগুলো শুধু model আবার বানাতে চাইলে লাগবে।

1. `thesis-18-2.ipynb` Kaggle-এ import করো, নাম দাও **Thesis_18.2**।
2. সেটিং:
   - Accelerator: **GPU T4**
   - **Internet On**
   - Add Input: **Thesis_1** আর **Thesis_2.1**
3. **Save & Run All** দাও। প্রায় ১.৫–২ ঘণ্টা লাগবে। Notebook প্রথমে নিজে একটা ছোট self-test চালায়, error থাকলে সেখানেই থেমে যায়।
4. চালানো শেষে Output থেকে `twaktriage_model_files.zip` ডাউনলোড করো। এর ভেতরে দুটো ফোল্ডার থাকবে:
   - `model/`: এখানে আছে `twaktriage.onnx`, `config.json`, `expected.json` আর `samples/`। এটা পুরোটা এই ফোল্ডারে (`index.html`-এর পাশে) রাখো।
   - `tables/`: থিসিসের জন্য app মডেলের ফল।

## ২. Internet-এ তোলা (GitHub Pages, বিনা খরচে)

1. GitHub-এ নতুন **public** repository বানাও, যেমন `twaktriage`।
2. এই ফোল্ডারের সব কিছু upload করো: `index.html`, `twaktriage.js`, `test.html`, `README.md` আর `model/` ফোল্ডার।
3. Repository-তে যাও: **Settings → Pages → Source: "Deploy from a branch" → Branch: `main`, folder `/ (root)` → Save**।
4. ১–২ মিনিট পরে link আসবে, যেমন `https://<username>.github.io/twaktriage/`।
5. প্রথমে **`.../test.html`** খোলো। "6 / 6 passed" দেখালে app ঠিক আছে। তারপর মূল link ফোনে খুলে দেখো।

> শুধু দুটো জায়গায় Internet লাগে:
> - onnxruntime-web (jsDelivr CDN থেকে)
> - বাংলা font (Google Fonts)
>
> ছবি বা উত্তর কোথাও পাঠানো হয় না।

## ৩. নিজের computer-এ চালানো (ঐচ্ছিক)

ফাইল সরাসরি double-click করে খুললে চলবে না, কারণ browser local ফাইল থেকে মডেল লোড করতে দেয় না। এই ফোল্ডারে terminal খুলে চালাও:

```
python -m http.server 8000
```

তারপর browser-এ খোলো `http://localhost:8000`।

## Triage-এর নিয়ম

1. মডেল ছয়টা রোগের প্রতিটার সম্ভাবনা দেয়। এই সম্ভাবনা temperature scaling দিয়ে ঠিক করা।
2. **সম্ভাব্য রোগের তালিকা** বানানো হয় conformal prediction দিয়ে। লক্ষ্য: আসল রোগটা ৯০% ক্ষেত্রে তালিকায় থাকবে।
3. **ক্যান্সার ঝুঁকি** হলো BCC, MEL আর SCC-এর সম্ভাবনার যোগফল। এর ওপর রং ঠিক হয়:
   - **লাল:** ঝুঁকি একটা সীমার বেশি → দ্রুত বিশেষজ্ঞ দেখান। সীমাটা validation রোগীদের দিয়ে এমনভাবে ঠিক করা যে প্রায় ৯৫% ক্যান্সার লাল পায়।
   - **সবুজ:** লাল নয়, আর NEV ও SEK (নিরীহ) মিলিয়ে সম্ভাবনা ৫০% বা বেশি → নজর রাখুন।
   - **হলুদ:** বাকি সব, যেমন ACK (প্রাক-ক্যান্সার) বা অনিশ্চিত → ডাক্তার দেখান।
4. মডেল ১৩টা প্রশ্নের লম্বা ফর্ম ব্যবহার করে না, কারণ ওটা এই dataset-এ shortcut তৈরি করে। শুধু ৮টা প্রশ্ন নেয়: বয়স, শরীরের জায়গা, চুলকানি, বড় হচ্ছে কিনা, ব্যথা, বদলেছে কিনা, রক্তপাত, উঁচু কিনা।

## লাইসেন্স ও কৃতজ্ঞতা

- **ডেটা:** PAD-UFES-20 (Pacheco et al., 2020, *Data in Brief*), CC BY 4.0। নমুনা ছবিগুলোও এই dataset থেকে।
- **Backbone:** MobileNetV3-Large, ImageNet weight, `timm` library থেকে।
- **Runtime:** onnxruntime-web (MIT)।
