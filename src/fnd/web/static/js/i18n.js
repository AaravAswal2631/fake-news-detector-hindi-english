/* English / Hindi interface text. English for static elements lives in the HTML itself; Hindi is below by data-i18n key.
   Dynamic strings (built by the other scripts) have both languages in DYNAMIC. */
(function () {
  "use strict";

  const HI = {
    "skip": "सीधे सामग्री पर जाएँ",
    "brand": "फ़र्ज़ी ख़बर जाँचक",
    "footer": "यह एक माइनर प्रोजेक्ट है (B.Tech CSE, AI/ML, SRM IST)। यह केवल यह देखता है कि पाठ कैसा दिखता है, यह नहीं कि वह सच है या नहीं। महत्वपूर्ण फ़ैसलों के लिए इस पर भरोसा न करें।",
    "nav.home": "मुख्य पृष्ठ", "nav.detector": "जाँचक", "nav.results": "नतीजे", "nav.how": "यह कैसे काम करता है", "nav.about": "परिचय",

    "home.h1": "किसी शीर्षक या दावे को जाँचें, और देखें कि मॉडल ने ऐसा जवाब क्यों दिया",
    "home.lead": "हिंदी या अंग्रेज़ी में कोई छोटा समाचार शीर्षक, सोशल मीडिया पोस्ट या लिंक डालें। आपको मिलेगा: एक फ़ैसला, मॉडल को कितना भरोसा है, किन शब्दों ने जवाब को प्रभावित किया, और ऐसे मिलते-जुलते दावे जिन्हें फ़ैक्ट-चेकर पहले जाँच चुके हैं।",
    "home.cta": "जाँचक आज़माएँ", "home.cta2": "यह कैसे काम करता है",
    "home.warn.t": "पहले यह पढ़ें",
    "home.warn.b": "यह टूल तथ्यों की जाँच नहीं करता। इसने सीखा है कि झूठे दावे और असली शीर्षक आम तौर पर कैसे दिखते हैं। जिन स्रोतों को इसने कभी नहीं देखा, उनके पाठ पर यह अक्सर ग़लत होता है, और कभी-कभी पूरे भरोसे के साथ ग़लत होता है। इसे सिर्फ़ एक संकेत मानें, सबूत नहीं।",
    "home.c1.t": "सावधानी वाला फ़ैसला",
    "home.c1.b": "संभवतः फ़र्ज़ी, संभवतः असली, या पक्का नहीं। जब मॉडल को काफ़ी भरोसा नहीं होता, तो वह अंदाज़ा लगाने की जगह यह कह देता है।",
    "home.c2.t": "उसके पीछे के शब्द",
    "home.c2.b": "हम बारी-बारी से हर शब्द हटाकर देखते हैं कि जवाब कितना बदलता है। जिन शब्दों ने जवाब को साफ़ तौर पर प्रभावित किया, उन्हें रंग दिया जाता है। अगर कोई शब्द अलग से नहीं उभरता, तो हम यही बताते हैं।",
    "home.c3.t": "मिलते-जुलते जाँचे गए दावे",
    "home.c3.b": "हम फ़ैक्ट-चेकरों द्वारा परखे गए लगभग 48,000 दावों में खोजते हैं। नज़दीकी मिलान अक्सर फ़ैसले से ज़्यादा काम का होता है, क्योंकि उसे किसी इंसान ने जाँचा है।",
    "home.nums": "प्रोजेक्ट आँकड़ों में",
    "home.n1": "हमारे अपने टेस्ट हिस्से पर macro-F1 (MuRIL, 3 बार)",
    "home.n2": "LIAR2 पर macro-F1, जो एक अलग स्रोत है: यही ईमानदार संख्या है",
    "home.n3": "5 स्रोतों से लेबल वाले हिंदी और अंग्रेज़ी पाठ (ट्रेन, वैलिडेशन और टेस्ट)",
    "home.nums.note": "पहली दो संख्याओं का यह अंतर ही इस प्रोजेक्ट की मुख्य खोज है। “नतीजे” पृष्ठ देखें।",

    "det.h1": "जाँचक",
    "det.lead": "एक छोटे शीर्षक या दावे (लगभग 30 शब्दों से कम) पर सबसे अच्छा चलता है, हिंदी (देवनागरी लिपि) या अंग्रेज़ी में।",
    "det.tab.text": "पाठ", "det.tab.url": "लिंक",
    "det.text.label": "शीर्षक या दावा",
    "det.text.ph": "यहाँ चिपकाएँ या लिखें",
    "det.examples": "उदाहरण आज़माएँ:",
    "det.url.label": "समाचार पृष्ठ का लिंक",
    "det.url.note": "सर्वर वह पृष्ठ डाउनलोड करता है, उसका शीर्षक और पाठ पढ़ता है, और शीर्षक की जाँच करता है। केवल सार्वजनिक वेब पृष्ठ चलते हैं। कुछ भी सहेजा नहीं जाता।",
    "det.go": "जाँचें", "det.clear": "साफ़ करें",
    "det.disc.t": "इस नतीजे का मतलब",
    "det.disc.b": "मॉडल यह परखता है कि पाठ उन झूठे दावों और असली शीर्षकों से कितना मिलता-जुलता दिखता है जो उसने देखे हैं। उसे नहीं पता कि पाठ सच है या नहीं। “संभवतः असली” कोई प्रमाणपत्र नहीं है, और “संभवतः फ़र्ज़ी” कोई सबूत नहीं है।",

    "res.h1": "नतीजे",
    "res.lead": "इस पृष्ठ की हर संख्या प्रोजेक्ट के अपने कोड से बनी मूल्यांकन फ़ाइलों से पढ़ी जाती है। कुछ भी हाथ से नहीं लिखा गया।",
    "res.models.h": "1. मॉडलों की तुलना",
    "res.models.p": "Macro-F1 (1.0 सबसे अच्छा; दो बराबर वर्गों के लिए 0.5 लगभग सिक्का उछालने जितना है)। “अपना टेस्ट हिस्सा” उन्हीं स्रोतों का अलग रखा गया डेटा है जिन पर मॉडल सीखा था। LIAR2 और ISOT ऐसे अलग स्रोत हैं जिन्हें मॉडल ने कभी नहीं देखा।",
    "res.loso.h": "2. जब पूरा एक स्रोत हटा दिया जाए",
    "res.loso.p": "हमने MuRIL को एक स्रोत के बिना सिखाया और उसी स्रोत पर जाँचा। सटीकता तेज़ी से गिरती है: मॉडल ने हर स्रोत की शैली भी आंशिक रूप से सीख ली थी।",
    "res.cal.h": "3. क्या भरोसे की संख्या ईमानदार है?",
    "res.cal.p": "जाने-पहचाने डेटा पर भरोसा और सटीकता मेल खाते हैं। दूसरे स्रोतों पर मॉडल जितना सही है, उससे कहीं ज़्यादा भरोसा जताता है। इसीलिए डेमो में “पक्का नहीं” जवाब है, और फिर भी यह हर समस्या हल नहीं करता।",
    "res.cross.h": "4. एक भाषा में सिखाना, दोनों में जाँचना",
    "res.isot.h": "5. एक मशहूर डेटासेट जो बहुत आसान है",
    "res.expl.h": "6. क्या रंगे गए शब्द सच में मायने रखते हैं?",
    "res.retr.h": "7. मिलते-जुलते दावों की खोज: कितनी बार मिलान वही दावा होता है?",

    "how.h1": "यह कैसे काम करता है",
    "how.s1.t": "पाठ साफ़ करना",
    "how.s1.b": "लिंक, हैशटैग, इमोजी और फ़ालतू खाली जगहें हटा दी जाती हैं, और अंत का पूर्णविराम भी हटाया जाता है, क्योंकि हमारे डेटा में इस छोटे चिह्न से भी लेबल का पता चल जाता था।",
    "how.s2.t": "भाषा पहचानना",
    "how.s2.b": "मॉडल देवनागरी में हिंदी और अंग्रेज़ी जानता है। अंग्रेज़ी अक्षरों में लिखी हिंदी (हिंग्लिश) और दूसरी भाषाओं के लिए ग़लत अंदाज़ा लगाने के बजाय साफ़ संदेश दिया जाता है।",
    "how.s3.t": "मॉडल से पूछना",
    "how.s3.b": "MuRIL, जो भारतीय भाषाओं पर पहले से सीखा हुआ भाषा मॉडल है, को लगभग 26,700 लेबल वाले हिंदी और अंग्रेज़ी पाठों पर फ़ाइन-ट्यून किया गया। वह यह संभावना देता है कि पाठ फ़र्ज़ी है।",
    "how.s4.t": "भरोसा न हो तो “पक्का नहीं” कहना",
    "how.s4.b": "फ़ैसला “संभवतः फ़र्ज़ी” या “संभवतः असली” तभी दिया जाता है जब मॉडल को कम से कम 99% भरोसा हो। वरना जवाब “पक्का नहीं” होता है। 99% हमने किसी दूसरे स्रोत के टेस्ट नतीजे देखकर चुना, इसलिए यह सोच-समझकर लिया गया फ़ैसला है, पूरी तरह सही नहीं।",
    "how.s5.t": "मायने रखने वाले शब्द दिखाना",
    "how.s5.b": "हम बारी-बारी से हर शब्द हटाकर देखते हैं कि जवाब कितना बदलता है। अगर सबसे ऊपर के शब्द हटाने पर जवाब अक्सर पलट जाता है, तो वे सच में मायने रखते थे; हमारे परीक्षण में ऐसा लगभग 76% बार हुआ, जबकि यादृच्छिक शब्दों के लिए लगभग 10%। कई पाठों में कोई एक शब्द अलग से नहीं उभरता, तब हम यही बताते हैं।",
    "how.s6.t": "जाँचे गए दावों में खोज",
    "how.s6.b": "पाठ की तुलना, अक्षरों के पैटर्न मिलाकर, फ़ैक्ट-चेकरों द्वारा परखे गए लगभग 48,000 दावों से की जाती है। 60% से कम समानता वाले मिलान छिपा दिए जाते हैं। हमारी हाथ से की गई जाँच में 70% या उससे ऊपर के सभी मिलान वही दावा थे। मिलान का मतलब यह नहीं कि आपका पाठ झूठा है: असली ख़बर किसी उसी घटना की अफ़वाह से मिल सकती है।",
    "how.gl": "इस प्रोजेक्ट में इस्तेमाल हुए शब्द",
    "gl.f1.t": "Macro-F1", "gl.f1.b": "0 से 1 के बीच का स्कोर जो फ़र्ज़ी और असली दोनों तरह के पाठों पर मॉडल के प्रदर्शन का औसत लेता है, ताकि मॉडल हमेशा बड़े समूह का अंदाज़ा लगाकर अच्छा न दिखे।",
    "gl.cal.t": "कैलिब्रेशन", "gl.cal.b": "क्या “90% भरोसा” का मतलब सच में 90% बार सही होना है।",
    "gl.ft.t": "फ़ाइन-ट्यूनिंग", "gl.ft.b": "ऐसे भाषा मॉडल को, जो पहले से पाठ पढ़ना जानता है, हमारे लेबल वाले उदाहरणों पर थोड़ा और सिखाना।",
    "gl.oos.t": "अलग स्रोत", "gl.oos.b": "दूसरे लोगों द्वारा दूसरी वेबसाइटों से इकट्ठा किया गया पाठ। यह जाँचने का सही तरीक़ा है कि मॉडल ने कुछ सामान्य सीखा या नहीं।",

    "about.h1": "इस प्रोजेक्ट के बारे में",
    "about.lead": "“हिंदी और अंग्रेज़ी के लिए फ़र्ज़ी ख़बर और ग़लत जानकारी जाँचक” तीसरे वर्ष का एक माइनर प्रोजेक्ट है (B.Tech CSE, AI/ML, SRM IST)। कोड, मूल्यांकन और यह साइट चरण-दर-चरण बनाए गए हैं, और हर संख्या रिपॉज़िटरी से दोबारा निकाली जा सकती है।",
    "about.lim.h": "सीमाएँ जो आपको पता होनी चाहिए",
    "about.lim1": "मॉडल यह पहचानता है कि पाठ कैसा दिखता है (जाँचा गया दावा या समाचार शीर्षक), यह नहीं कि वह सच है या नहीं। हमारे डेटा में पाठ का स्रोत ही उसका लेबल बता देता है, और मॉडल ने यह आंशिक रूप से सीख लिया।",
    "about.lim2": "जिन स्रोतों पर वह नहीं सीखा, उनके डेटा पर सटीकता लगभग 0.58 macro-F1 (LIAR2) तक गिर जाती है। एक अलग रखे गए स्रोत पर वह केवल 22% बार सही था।",
    "about.lim3": "अनजान स्रोतों पर उसका भरोसा बहुत ज़्यादा होता है। “पक्का नहीं” इसे घटाता है, पूरी तरह हटाता नहीं।",
    "about.lim4": "वह शीर्षक और छोटे दावे पढ़ता है। लंबे लेख और हिंग्लिश समर्थित नहीं हैं।",
    "about.lim5": "अभी हाथ से इकट्ठा किया गया कोई टेस्ट सेट नहीं है। हमारे अपने इकट्ठा किए टेस्ट आइटम बाद में जोड़े जाएँगे।",
    "about.lim6": "मिलते-जुलते दावों की खोज एक ही भाषा के भीतर काम करती है, और रोज़मर्रा की पोस्टों के छोटे हिस्से को ही कवर करती है।",
    "about.priv.h": "निजता",
    "about.priv.b": "आप जो पाठ और लिंक डालते हैं, उनका विश्लेषण मेमोरी में होता है; उन्हें सहेजा या लॉग नहीं किया जाता। लिंक के लिए सर्वर वह पृष्ठ एक बार डाउनलोड करता है; निजी और भीतरी पते वह मना कर देता है। आपकी भाषा की पसंद सिर्फ़ आपके अपने ब्राउज़र में रहती है।",
    "about.data.h": "डेटा और मॉडल",
    "about.data.lic": "कई डेटासेट केवल शोध-उपयोग की अनुमति देते हैं। यह प्रोजेक्ट अध्ययन के लिए है, उत्पाद नहीं।",
    "about.ui.h": "हिंदी इंटरफ़ेस के बारे में",
    "about.ui.b": "इस साइट का हिंदी पाठ प्रोजेक्ट के लेखक ने लिखा है और किसी पेशेवर अनुवादक ने इसकी समीक्षा नहीं की है। सुधार के सुझाव स्वागत योग्य हैं।"
  };

  /* Strings that scripts build while the page runs. {n} style slots are filled by t(). */
  const DYNAMIC = {
    en: {
      "ex.1": "Drinking hot water every hour kills the coronavirus",
      "ex.2": "City council approves new budget for road repairs",
      "ex.3": "सरकार ने सभी नागरिकों को मुफ़्त मोबाइल फ़ोन देने की घोषणा की",
      "ex.long": "Example",
      "count": "{n} characters",
      "busy": "Checking…",
      "empty": "Please type or paste some text first.",
      "emptyUrl": "Please enter a link first.",
      "net": "Could not reach the server. Is it running?",
      "tooMany": "Too many requests. Please wait a moment and try again.",
      "v.fake": "Likely fake", "v.real": "Likely real", "v.uncertain": "Not sure", "v.unsupported": "Cannot judge this text",
      "v.fake.d": "It looks like the false claims the model learned from.",
      "v.real.d": "It looks like the real headlines the model learned from.",
      "v.uncertain.d": "The model is not confident enough to say. This is the honest answer for many texts.",
      "conf": "Model confidence: {p}%",
      "meter": "Chance the text is fake, as the model sees it",
      "meter.real": "Real", "meter.fake": "Fake",
      "meter.tau": "The model gives a verdict only outside the two marks (confidence of {t}% or more).",
      "n.empty": "Nothing to check: the text is empty.",
      "n.hinglish": "This looks like Hindi typed in English letters (Hinglish). The model was trained on Hindi in Devanagari script and on English only, so it gives no verdict. Try the Devanagari version.",
      "n.other": "The language is not Hindi or English, so the model gives no verdict.",
      "n.too_short": "After cleaning, fewer than 3 words are left: too little to judge.",
      "w.long_text": "This text is long. The model works best on short headlines and claims, and was less accurate on long texts.",
      "w.very_short": "Very short texts are the hardest for the model. Treat the answer with extra care.",
      "w.cut_text": "Only the first 150 words were used.",
      "src.title": "Checked the page title from {host}",
      "src.text": "The page has no usable title, so the start of its text from {host} was checked",
      "x.h": "Words that pushed the answer",
      "x.hl": "Highlighted words changed the model’s answer the most when removed.",
      "x.fake": "towards fake", "x.real": "towards real",
      "x.none": "No single word stands out: the answer comes from the text as a whole, so we do not highlight anything.",
      "x.text": "Text that was checked",
      "s.h": "Similar claims that fact-checkers have looked at",
      "s.none": "No close match found among about 48,000 fact-checked claims. That does not mean the text is true or false.",
      "s.note": "A match shows a similar claim was checked; it does not prove your text is false, because real reports can resemble rumours about the same event.",
      "s.close": "Close match", "s.possible": "Possible match",
      "s.rating": "Rating", "s.by": "by {p}", "s.read": "Read the fact-check",
      "s.sim": "similarity {n}%",
      "r.fail": "Could not load the results.",
      "r.model": "Model", "r.test": "Own test split", "r.hi": "Hindi", "r.en": "English", "r.liar2": "LIAR2", "r.liar2auc": "LIAR2 AUC", "r.isot": "ISOT", "r.xfact": "X-Fact Hindi: fake texts caught",
      "m.majority": "Always guess the larger class", "m.style_only": "Writing style only (length, punctuation)", "m.word_lr": "Words + logistic regression", "m.char_svm": "Character n-grams + SVM",
      "m.muril": "MuRIL (fine-tuned)", "m.xlmr": "XLM-R (fine-tuned)",
      "r.oracle": "For reference: guessing the label from the data source alone, never reading the text, scores {n} on our own test split. A model must beat this to have learned more than the source.",
      "l.source": "Held-out source", "l.rows": "Texts", "l.seen": "Accuracy when in training", "l.unseen": "Accuracy when left out", "l.svm": "Classical model, left out",
      "c.data": "Data", "c.acc": "Accuracy", "c.conf": "Mean confidence", "c.ece": "Calibration error", "c.wrong": "Sure (90%+) and wrong",
      "c.test": "Own test split", "c.liar2": "LIAR2", "c.isot": "ISOT", "c.xfact_hi": "X-Fact Hindi",
      "x.train": "Trained on", "x.hi": "Hindi only", "x.en": "English only", "x.testhi": "Tested on Hindi", "x.testen": "Tested on English",
      "isot.t": "In the ISOT dataset, the rule “the text contains ‘Reuters’, so it is real” is right {n}% of the time. Models trained on it score {a} inside ISOT but only {b} on our own data and {c} on LIAR2. High scores on ISOT show that a model found the shortcut, not that it understands news.",
      "expl.t": "Only {s}% of texts have a single clearly standout word. For those, removing the top three highlighted words flips the model’s answer {f}% of the time, against {r}% for three random words. So the highlights are meaningful when they appear, and we show them only then.",
      "retr.t": "Judged by hand (one rater, the project author): at similarity 70% or above, {a1} of {n1} matches were the same claim; at 60% or above, {a2} of {n2}. This is a small sample, so treat it as a rough guide.",
      "unavail": "This section is not available because its report file is missing."
    },
    hi: {
      "ex.1": "हर घंटे गर्म पानी पीने से कोरोना वायरस मर जाता है",
      "ex.2": "नगर परिषद ने सड़क मरम्मत के लिए नया बजट मंज़ूर किया",
      "ex.3": "Government announces free smartphones for every citizen",
      "ex.long": "उदाहरण",
      "count": "{n} अक्षर",
      "busy": "जाँच हो रही है…",
      "empty": "कृपया पहले कुछ पाठ लिखें या चिपकाएँ।",
      "emptyUrl": "कृपया पहले कोई लिंक डालें।",
      "net": "सर्वर तक नहीं पहुँचा जा सका। क्या वह चल रहा है?",
      "tooMany": "बहुत ज़्यादा अनुरोध। कृपया थोड़ी देर रुककर फिर कोशिश करें।",
      "v.fake": "संभवतः फ़र्ज़ी", "v.real": "संभवतः असली", "v.uncertain": "पक्का नहीं", "v.unsupported": "इस पाठ पर फ़ैसला नहीं दे सकते",
      "v.fake.d": "यह उन झूठे दावों जैसा दिखता है जिनसे मॉडल ने सीखा है।",
      "v.real.d": "यह उन असली शीर्षकों जैसा दिखता है जिनसे मॉडल ने सीखा है।",
      "v.uncertain.d": "मॉडल को कुछ कहने लायक़ भरोसा नहीं है। कई पाठों के लिए यही ईमानदार जवाब है।",
      "conf": "मॉडल का भरोसा: {p}%",
      "meter": "मॉडल की नज़र में पाठ के फ़र्ज़ी होने की संभावना",
      "meter.real": "असली", "meter.fake": "फ़र्ज़ी",
      "meter.tau": "मॉडल फ़ैसला तभी देता है जब नतीजा दोनों निशानों से बाहर हो (भरोसा {t}% या उससे ज़्यादा)।",
      "n.empty": "जाँचने को कुछ नहीं: पाठ ख़ाली है।",
      "n.hinglish": "यह अंग्रेज़ी अक्षरों में लिखी हिंदी (हिंग्लिश) लगती है। मॉडल देवनागरी हिंदी और केवल अंग्रेज़ी पर सीखा है, इसलिए वह कोई फ़ैसला नहीं देता। इसे देवनागरी में लिखकर आज़माएँ।",
      "n.other": "भाषा हिंदी या अंग्रेज़ी नहीं है, इसलिए मॉडल कोई फ़ैसला नहीं देता।",
      "n.too_short": "सफ़ाई के बाद 3 से कम शब्द बचे हैं: परखने के लिए बहुत कम।",
      "w.long_text": "यह पाठ लंबा है। मॉडल छोटे शीर्षकों और दावों पर सबसे अच्छा चलता है, और लंबे पाठों पर कम सही था।",
      "w.very_short": "बहुत छोटे पाठ मॉडल के लिए सबसे कठिन हैं। जवाब को अतिरिक्त सावधानी से लें।",
      "w.cut_text": "केवल पहले 150 शब्द इस्तेमाल हुए।",
      "src.title": "{host} के पृष्ठ का शीर्षक जाँचा गया",
      "src.text": "पृष्ठ का कोई काम का शीर्षक नहीं मिला, इसलिए {host} के पाठ की शुरुआत जाँची गई",
      "x.h": "जिन शब्दों ने जवाब को प्रभावित किया",
      "x.hl": "रंगे हुए शब्द हटाने पर मॉडल का जवाब सबसे ज़्यादा बदला।",
      "x.fake": "फ़र्ज़ी की ओर", "x.real": "असली की ओर",
      "x.none": "कोई एक शब्द अलग से नहीं उभरता: जवाब पूरे पाठ से आता है, इसलिए हम कुछ नहीं रंगते।",
      "x.text": "जो पाठ जाँचा गया",
      "s.h": "मिलते-जुलते दावे जिन्हें फ़ैक्ट-चेकर देख चुके हैं",
      "s.none": "लगभग 48,000 जाँचे गए दावों में कोई नज़दीकी मिलान नहीं मिला। इसका मतलब यह नहीं कि पाठ सच या झूठ है।",
      "s.note": "मिलान बताता है कि मिलता-जुलता दावा जाँचा जा चुका है; इससे यह साबित नहीं होता कि आपका पाठ झूठा है, क्योंकि असली रिपोर्ट भी उसी घटना की अफ़वाहों जैसी लग सकती हैं।",
      "s.close": "नज़दीकी मिलान", "s.possible": "संभावित मिलान",
      "s.rating": "रेटिंग", "s.by": "{p} द्वारा", "s.read": "फ़ैक्ट-चेक पढ़ें",
      "s.sim": "समानता {n}%",
      "r.fail": "नतीजे लोड नहीं हो सके।",
      "r.model": "मॉडल", "r.test": "अपना टेस्ट हिस्सा", "r.hi": "हिंदी", "r.en": "अंग्रेज़ी", "r.liar2": "LIAR2", "r.liar2auc": "LIAR2 AUC", "r.isot": "ISOT", "r.xfact": "X-Fact हिंदी: पकड़े गए फ़र्ज़ी पाठ",
      "m.majority": "हमेशा बड़े वर्ग का अंदाज़ा", "m.style_only": "सिर्फ़ लिखने की शैली (लंबाई, विराम चिह्न)", "m.word_lr": "शब्द + लॉजिस्टिक रिग्रेशन", "m.char_svm": "अक्षर n-gram + SVM",
      "m.muril": "MuRIL (फ़ाइन-ट्यून)", "m.xlmr": "XLM-R (फ़ाइन-ट्यून)",
      "r.oracle": "तुलना के लिए: पाठ पढ़े बिना सिर्फ़ डेटा के स्रोत से लेबल का अंदाज़ा लगाने पर हमारे अपने टेस्ट हिस्से पर {n} स्कोर मिलता है। मॉडल को इससे बेहतर होना चाहिए, तभी माना जाए कि उसने स्रोत से ज़्यादा सीखा।",
      "l.source": "अलग रखा गया स्रोत", "l.rows": "पाठ", "l.seen": "ट्रेनिंग में होने पर सटीकता", "l.unseen": "हटाए जाने पर सटीकता", "l.svm": "क्लासिकल मॉडल, हटाए जाने पर",
      "c.data": "डेटा", "c.acc": "सटीकता", "c.conf": "औसत भरोसा", "c.ece": "कैलिब्रेशन त्रुटि", "c.wrong": "पक्का (90%+) और ग़लत",
      "c.test": "अपना टेस्ट हिस्सा", "c.liar2": "LIAR2", "c.isot": "ISOT", "c.xfact_hi": "X-Fact हिंदी",
      "x.train": "किस पर सिखाया", "x.hi": "सिर्फ़ हिंदी", "x.en": "सिर्फ़ अंग्रेज़ी", "x.testhi": "हिंदी पर जाँच", "x.testen": "अंग्रेज़ी पर जाँच",
      "isot.t": "ISOT डेटासेट में यह नियम कि “पाठ में ‘Reuters’ है, इसलिए वह असली है” {n}% बार सही बैठता है। उस पर सीखे मॉडल ISOT के भीतर {a} स्कोर करते हैं, पर हमारे अपने डेटा पर सिर्फ़ {b} और LIAR2 पर {c}। ISOT पर ऊँचा स्कोर बताता है कि मॉडल ने शॉर्टकट ढूँढ लिया, यह नहीं कि वह ख़बरें समझता है।",
      "expl.t": "सिर्फ़ {s}% पाठों में कोई एक शब्द साफ़ तौर पर अलग से उभरता है। उनमें, रंगे गए शीर्ष तीन शब्द हटाने पर मॉडल का जवाब {f}% बार पलट जाता है, जबकि तीन यादृच्छिक शब्दों के लिए {r}%। यानी रंगे शब्द जब दिखते हैं तब मायने रखते हैं, और हम उन्हें तभी दिखाते हैं।",
      "retr.t": "हाथ से परखा गया (एक परखने वाला, प्रोजेक्ट के लेखक): 70% या उससे ज़्यादा समानता पर {n1} में से {a1} मिलान वही दावा थे; 60% या उससे ज़्यादा पर {n2} में से {a2}। यह छोटा नमूना है, इसलिए इसे मोटा अंदाज़ा मानें।",
      "unavail": "यह भाग उपलब्ध नहीं है क्योंकि इसकी रिपोर्ट फ़ाइल नहीं मिली।"
    }
  };

  const KEY = "fnd-lang";
  let lang = "en";

  function t(key, values) {
    const table = DYNAMIC[lang] || DYNAMIC.en;
    let text = Object.prototype.hasOwnProperty.call(table, key) ? table[key] : (DYNAMIC.en[key] || key);
    if (values) for (const name of Object.keys(values)) text = text.split("{" + name + "}").join(String(values[name]));
    return text;
  }

  function apply() {
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      if (!el.hasAttribute("data-en")) el.setAttribute("data-en", el.textContent);
      const key = el.getAttribute("data-i18n");
      el.textContent = lang === "hi" && HI[key] ? HI[key] : el.getAttribute("data-en");
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
      if (!el.hasAttribute("data-en-ph")) el.setAttribute("data-en-ph", el.getAttribute("placeholder"));
      const key = el.getAttribute("data-i18n-placeholder");
      el.setAttribute("placeholder", lang === "hi" && HI[key] ? HI[key] : el.getAttribute("data-en-ph"));
    });
    document.querySelectorAll(".lang button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-lang") === lang)); });
    document.dispatchEvent(new CustomEvent("fnd-lang-change", { detail: { lang: lang } }));
  }

  function setLang(next) {
    lang = next === "hi" ? "hi" : "en";
    try { localStorage.setItem(KEY, lang); } catch (e) { /* private mode: just do not remember */ }
    apply();
  }

  function init() {
    try { lang = localStorage.getItem(KEY) === "hi" ? "hi" : "en"; } catch (e) { lang = "en"; }
    document.querySelectorAll(".lang button").forEach(function (b) { b.addEventListener("click", function () { setLang(b.getAttribute("data-lang")); }); });
    apply();
  }

  window.FND = window.FND || {};
  window.FND.t = t;
  window.FND.lang = function () { return lang; };
  window.FND.initI18n = init;
})();
