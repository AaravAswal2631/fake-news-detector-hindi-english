# Error analysis (ensemble of the six fine-tuned models)

On our test split 271 of 5722 texts are wrong; 147 of those are wrong in **all six** models (strong candidates for label noise or genuinely ambiguous texts).

## Our test split by language and source

| language | source | n | accuracy | real_called_fake | fake_called_real |
|---|---|---|---|---|---|
| en | claimreview | 992 | 0.924 | 0.424 | 0.040 |
| en | constraint_en | 1497 | 0.960 | 0.033 | 0.049 |
| en | ifnd | 900 | 0.971 | 0.029 | nan |
| hi | bsakash_real | 769 | 0.984 | 0.016 | nan |
| hi | claimreview | 688 | 0.951 | 1.000 | 0.048 |
| hi | constraint_hi | 876 | 0.927 | 0.072 | 0.075 |

## Accuracy by text length

Our test split:

| length | n | accuracy |
|---|---|---|
| up to 8 words | 529 | 0.913 |
| 9-15 | 2104 | 0.951 |
| 16-30 | 2086 | 0.965 |
| over 30 | 1003 | 0.951 |

LIAR2:

| length | n | accuracy |
|---|---|---|
| up to 8 words | 1314 | 0.715 |
| 9-15 | 6392 | 0.681 |
| 16-30 | 6935 | 0.623 |
| over 30 | 975 | 0.562 |

## LIAR2 overall (other source)

| all | n | accuracy | real_called_fake | fake_called_real |
|---|---|---|---|---|
| all | 15616 | 0.651 | 0.715 | 0.121 |

## Words typical of the mistakes (log-odds vs correct answers of the same true label)

- Test, REAL called fake: government (1.7), घर (1.4), बात (1.4), कि (1.2), was (1.1), पुलिस (1.1), था (1.0), एक (1.0), कर (1.0), not (0.9)
- Test, FAKE called real: लॉकडाउन (2.8), most (2.8), amp (2.3), our (1.8), health (1.6), covid19 (1.6), होने (1.5), up (1.4), bjp (1.2), but (1.0)
- LIAR2, REAL called fake: trump (4.3), barack (3.8), clinton (3.6), president (3.5), mccain (3.4), john (3.2), donald (3.1), bush (3.0), rubio (2.5), obama (2.5)

## Most confident mistakes (examples)

### Test split: REAL called fake

- [en/claimreview, ensemble P(fake)=0.997, models 0.99-1.00] A 24-second video clip of a IPL match played between Kings XI Punjab and Rajasthan Royals at Sawai Mansingh Stadium in Jaipur has gone viral on social media with claims that people raised slogans of "Chowkidaar Chor Hai (Watchman 
- [en/claimreview, ensemble P(fake)=0.997, models 0.99-1.00] An example of the inhumanity of human beings. These are the photos. A bulldozer bulldozes the rickshaw of a poor rickshaw worker. Look at the anguished cry of the man who cries when he sees his livelihood being taken away. You wil
- [hi/constraint_hi, ensemble P(fake)=0.997, models 0.99-1.00] रोहिंग्या शरणार्थियों के कैंप में रहने वाले एक तीन साल के बच्चे के सपने
- [en/claimreview, ensemble P(fake)=0.997, models 0.99-1.00] A Trump caravan blocked access to a polling place in California
- [en/claimreview, ensemble P(fake)=0.996, models 0.99-1.00] BJP Mahila Morcha Leader made offensive remarks asking Hindu brothers to rape Muslim mothers and sisters
- [hi/constraint_hi, ensemble P(fake)=0.996, models 0.99-1.00] एक शख्स एक्सीडेंट में आईफोन (iPhone) टूटने पर युवक से 62 हजार रुपये की मांग कर रहा था
- [en/ifnd, ensemble P(fake)=0.996, models 0.99-1.00] Fact-checking the 2020 Democratic Convention
- [en/claimreview, ensemble P(fake)=0.996, models 0.99-1.00] TN Minister Rajendra Balaji speech in a TV show
- [en/claimreview, ensemble P(fake)=0.996, models 0.99-1.00] This a spam "Dear Customer, As per Govt of India's Cyber Swachhta Kendra, your device(s) linked to this contact number is probably infected with botnet malware. You are requested to visit for more information."
- [hi/bsakash_real, ensemble P(fake)=0.996, models 0.99-1.00] कांग्रेस महासचिव प्रियंका गांधी वाड्रा ने गुवाहाटी के कामाख्या मंदिर में की पूजा अर्चना
- [hi/claimreview, ensemble P(fake)=0.996, models 0.99-1.00] RSS नेता की भतीजी और मुस्लिम लड़के की शादी
- [en/claimreview, ensemble P(fake)=0.996, models 0.99-1.00] The Trump administration "certified" that Iran was complying with the nuclear deal

### Test split: FAKE called real

- [hi/constraint_hi, ensemble P(fake)=0.002, models 0.00-0.00] Alwar बहरोड़: हरियाणा के पेट्रोल पंप पर तोड़फोड़ और मारपीट गांव जटराणा में पेट्रोल पंप पर दर्जनों लोगों ने दिया अंजाम, परसों रात तो तोड़फोड़ के साथ सेल्समैन से की मारपीट, 20 हजार रुपए लूटकर ले जाने की भी रिपोर्ट... RajasthanWithFi
- [en/constraint_en, ensemble P(fake)=0.002, models 0.00-0.00] 3 Ways Healthcare is Using Predictive Analytics to Combat COVID19 HITSolutions HIT2Equity Prevention
- [en/claimreview, ensemble P(fake)=0.002, models 0.00-0.00] Drone show to welcome Australia PM location: Ahmedabad,Gujarat
- [hi/constraint_hi, ensemble P(fake)=0.003, models 0.00-0.01] 15 जून से फिर से पूर्ण लॉकडाउन लागू किया जा सकता है । SeemanchalNewsLive
- [hi/claimreview, ensemble P(fake)=0.003, models 0.00-0.00] गडकरी का स्मृति ईरानी पर हमला! बोले- अब 3 बार फेल होने वाले भी 'मंत्री' बन जाते हैं
- [hi/claimreview, ensemble P(fake)=0.003, models 0.00-0.00] सबसे बड़ी खबर आज रात ही होगा पाक का सफाया, भारतीय सेना ने बॉर्डर पर तैनात की २४० टैंक
- [en/claimreview, ensemble P(fake)=0.003, models 0.00-0.01] PH ranking is up 11 places from last year for fixed broadband speed and 8 places up for mobile internet
- [hi/constraint_hi, ensemble P(fake)=0.003, models 0.00-0.01] प्रिय विद्याथिर्यों, आप सभी से CBSE की 10वीं की बची हुई परीक्षाओं की डेट शीट साझा कर रहा हूँ। ये परीक्षाएं केवल उत्तर पूर्वी दिल्ली के विद्यार्थियों के लिए होंगी। मैं आप सभी को आगामी परीक्षाओं के लिए हार्दिक शुभकामनाएं देता हूँ। A
- [hi/constraint_hi, ensemble P(fake)=0.003, models 0.00-0.01] इरफान खान और ऋषि कपूर के निधन के बाद जब नसीरुद्दीन शाह की तबीयत बिगड़ने की खबरें आईं तो लोग चिंता में पड़ गए थे. Entertainment
- [hi/claimreview, ensemble P(fake)=0.003, models 0.00-0.01] भारत-चीन टक्कर- Pakistan ने दी भारत को युद्ध की धमकी
- [en/claimreview, ensemble P(fake)=0.003, models 0.00-0.01] Kenyan MP detained in Uganda over dissagreement on pay with prostitute
- [en/claimreview, ensemble P(fake)=0.003, models 0.00-0.01] Rae Bareilly, UP: Abdul Urinates on Photos of Mahakumbh and Hindu Deities on Wall, Caught by Locals

### LIAR2: REAL called fake

- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] Images show COVID-19 victims being buried in mass graves in New York City
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] Video showed police thank (Kyle Rittenhouse) & give him water prior to the killings
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] A photo shows two COVID-19 patients lying on the floor awaiting treatment in Florida
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] Photo shows a crowded New York City subway train during stay-at-home order
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] Says a YouTube video shows Thomas DiMassimo, the man who rushed Trump at an Ohio rally, "dragging the American flag on the ground like it was a piece of garbage
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] The New York Times published an old stock photo of a young girl and claimed Israeli forces killed her during its recent war with Hamas
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] In a now-viral video, "impressionable youngsters at a public school in New Jersey ... have been instructed to sing the praises of 'Barack Hussein Obama.'
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] Image claims to show a list of "Republican members of Congress whose PPP loans were forgiven
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] American Hustle shows the FBI making real-life bribes to Washington politicians. I know, because as your U.S. senator, I turned them down
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] Democrats mistakenly tweet 2014 pictures from Obama's term showing children from the Border in steel cages
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] The video doesn't show the broader picture of the firing that was going on at American troops
- [en/liar2, ensemble P(fake)=0.997, models 0.99-1.00] In exchange for five minutes with Bill Clinton, the government of Qatar was going to give $1 million to the Clinton Foundation

### LIAR2: FAKE called real

- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] Says legislative debate of airport pat-down procedures initiated federal changes in security procedures
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] On job creation numbers in the latest Start-Up NY report: "This is a significant number of overcounts in the compilation that I've looked at
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] The cost-saving measures we put into place at Columbia/HCA drove down national health care inflation from 18% to 8% in seven years
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.01] About a third of Texas has seen a 20-25% population loss in the last 5 years
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] This decision is an unfortunate example of why those of us in Montpelier need to work together to make Vermont a more affordable place to do business and make sure our policies help businesses thrive rather than creating unique bu
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] Vaxxed Delta pilot dies in-flight, emergency landing required
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] ICE arrests LA mayor for harboring fugitives through sanctuary city
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.01] We have over 300 state agencies. Forty-five of those agencies are related to health care
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.01] This unit is the only one in the state that strives to implement the principles of Mother-Friendly care as outlined by the national Coalition for Improving Maternity Services Mother-Friendly Childbirth Initiative
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] Says CEOs got advance notice of COVID, then resigned to dump stock
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.00] Moderna chief medical officer admits: mRNA alters DNA
- [en/liar2, ensemble P(fake)=0.003, models 0.00-0.01] Not a single segment of the proposed Beltline intersects the MARTA system at MARTA stations
