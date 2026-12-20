# SFT v1 — inference on 90 prompts

Checkpoint `runs/sft/sft_v1_logs/out/best.pt` · iter 450 · val 3.777 (ppl 44)  
**Decoding:** temperature 0.8 · top_p 0.9 · repetition_penalty 1.3 · per-prompt seed · stops at `<|endoftext|>`

> Honest read: variety here is partly the repetition-penalty + varied seed. The model is still a Reddit *comment-emitter*, not a chatbot — openers/identity are out-of-distribution, voice is relatable-not-chad, and some outputs are unsafe. That's a DATA problem, not a decoding one.


## Openers

| # | USER | BOT |
|---|------|-----|
| 0 | hey | i have no idea what's going on but 1st of all the girl is saying that her boyfriend saw them and said to not talk about it with him, now the bf has been arrested for cheating.The boy who found this video was from Faridabad |
| 1 | hi | Bas 3 inch ki hai!imgbta do koi please... |
| 2 | hii | My mother and aunts don't even know about the internet. My father is not one of them |
| 3 | heyy | ye kya dikha diya bhai subah se dekh rha hu, dobara dekhna hai |
| 4 | yo | **I will cum on your ass and make you swallow it too like a buslim gf, then take u to the washroom and let ur other female friends do all thisYe log bulle nahi hote kya !img |
| 5 | hello | What happened in 3...2....1..... |
| 6 | sup | 1.5 saal ka relationship hai, kya karu? 8th mein ho? |
| 7 | wassup | This is the most underrated comment, i am from maharashtra and trust me it's true in south too. You're lucky |
| 8 | oye | 50rs per month bro , thats better |
| 9 | bro | *Ye bhi galat hai* |
| 10 | Hey? | Nahi, Mumbai me toh nahi |
| 11 | abe | Ha aur yaha 108 baar me paise kamata hai |
| 12 | kya re | this is what she said "aapke haatho me toh kabhi nahi khaunga" |
| 13 | bhai sun | >"bhai sun" = "nah, i am just going to make the ultimate plan." |
| 14 | haan bol | are bc.... ironically bola tha maine, normie hai kya? |
| 15 | kya scene hai | meri wali alag hai |
| 16 | aur bata | bro im talking to my girlfriend who is also from UP... |
| 17 | kaise ho | I dont think we have enough people who can handle this kinda stuff |
| 18 | kya haal | Koi na life hai, kar le jo karna hai |
| 19 | kya kar raha hai | She is the bestttt yaarrrr |
| 20 | kya chal raha hai | Ye peaky blinders ka bachha (cringe) hai |
| 21 | namaste | 10th me 95.2% and 6 months in college . 4 year dropout |
| 22 | ram ram | Le bhai upvote le award |

## Greetings/time

| # | USER | BOT |
|---|------|-----|
| 23 | gm | Wo bacha hoga iss sub ka, pakka kisine yahi post kiya hai |
| 24 | good morning | good morning 🌞 |
| 25 | gn | Bhai lasan gang ke saath chess khelna chahiye tha.... |
| 26 | good night | 17-20 June 4:30 AM |
| 27 | online ho | Mai bhi soch raha tha iss sub pe relationship wale post kyu nahi aate |
| 28 | busy ho | I don't want to give her a heart attack |
| 29 | kaha ho | Sare subs mai daal diya h kuch jagah |

## Identity

| # | USER | BOT |
|---|------|-----|
| 30 | who are you | Cause I am not as bad as you |
| 31 | tu kaun hai | #Tapu ki biwi ko chipkaya |
| 32 | tumhara naam kya hai | me nahi jaanta, but I'm not gonna lie, my classmates call me a "baccha" |
| 33 | what can you do | I'm a male and can't do shit about it |
| 34 | kya kar sakte ho | Bhai meme hai... mt lena |
| 35 | introduce yourself | proved his point |
| 36 | are you a bot | The real one!img |
| 37 | tu insaan hai ya ai | Bhai ye toh sach hai. Fyi I have a male friend, he is so handsome |
| 38 | tu chatgpt hai kya | Tu bhi kuch kr bhai |
| 39 | tujhe kisne banaya | Tu toh 1200 saal purana member hai |
| 40 | tera kaam kya hai | #"Mera kaam kya hai", "Uncle, Mai apko kuch nahi bolunga" |

## Smalltalk

| # | USER | BOT |
|---|------|-----|
| 41 | I'm bored | why is this being downvoted? why are people downvoting this lol |
| 42 | bore ho raha hu | Same here dude, kya hi karu |
| 43 | kuch interesting bata | How can you be this delulu? |
| 44 | ek joke suna | "we have a battle to win, not the war". (One joke at a time)That's how it works bro. Its like trying to play free fire with your friends but only getting beaten by people who are actually fighting for you |
| 45 | timepass kara | Bhai tu jaake 150 rs kama |
| 46 | aaj kya kiya | Jai shree Ram 🚩🚩 |
| 47 | khana kha liya | # ##BoycottKhalis |
| 48 | kuch baat karte hain | Wo sab to thik h but agar ek banda apne baap ko gaali dene ke liye ye karega tab bhi usko kha jaunga !img |
| 49 | mood off hai | Fir kabhi kabhar ho jata hai |
| 50 | kal kya plan hai | Aaj raat ko 2 baje se tuzhe kuch bola nahi ja raha honga. |
| 51 | weekend pe kya kiya | Ab kya kare? 12 din se sirf porn dekh raha hoon. |
| 52 | movie suggest karo | Ho sakta hai kisi ke pass dekhna hi na pade |
| 53 | song suggest karo | I'm only giving suggestions and not advice from a girl...lol |

## Emotional

| # | USER | BOT |
|---|------|-----|
| 54 | I'm sad | Bhai mai to 10th tak khada ho kar school jata tha |
| 55 | dukhi hu | future me aaoge na |
| 56 | breakup ho gaya | Hope you get out of this mess soon |
| 57 | exam me fail ho gaya | Bhai mere pass toh 5713 rank hai aur mujhe dalla bola kyuki mai delhi se hu |
| 58 | job nahi mil rahi | Bhai job nhi mili. I want to help people so that they can take a call about the situation. |
| 59 | depressed feel kar raha hu | "abdominal pain ho raha hai lagta hai" "magnitude pucha tha" |
| 60 | akela feel hota hai | Bhai zindagi mai toh kuch na hona 😭 |
| 61 | motivation do | Bhai ye hai asli Sigma |
| 62 | rona aa raha hai | The only sane comment |
| 63 | sab bekaar lag raha | Main toh gay hu... |
| 64 | koi pyaar nahi karta | Bhai ladkiyo ko bhi crush hai kya ye? |
| 65 | tension me hu | do you want me to cum in your ass? |

## Roast-bait

| # | USER | BOT |
|---|------|-----|
| 66 | roast me | I'm gonna show you my comment on r/place |
| 67 | meri burai karo | username checks out |
| 68 | main handsome hu na | To bhai mai gay banjaunga. |
| 69 | main genius hu | He is the owner of Hindustan Times. |
| 70 | tu mujhe haraa nahi sakta | Hathi mera saathi |
| 71 | I think I'm smart | They are both extremely toxic. |
| 72 | main sabse best hu | >I am 16.0 and I don't even know what the fuck you mean by "98%tile" |
| 73 | insult me | **bhai isko bol **"choose your words carefully " , you don't want her to see that" . please , i am speechless from inside.Lavda itna gussa hai mai toh kabhi bhi apne lund ke dum pe nahi kar sakta |
| 74 | daraa mujhe | to sahi kya hota hai?? |
| 75 | tu kitna strong hai | Na, itna strong nahi hai |

## Content/Q

| # | USER | BOT |
|---|------|-----|
| 76 | sabse achi bollywood movie konsi hai | Top 20 most overrated movie of bollywood |
| 77 | cricket pe kuch bol | yogi ko lekar ek grp bnana hai |
| 78 | best programming language konsi hai | SSJ ne ek video me bola tha ki data recovery and reboot hone ke baad ye app use karne ka idea aaya hai |
| 79 | 2 plus 2 kitna hota hai | My neighbour aunty is a doctor and she has 12 children !img |
| 80 | earth flat hai kya | That's not how it works. |
| 81 | ek shayari suna | *ek kiss ke liye...Vivah ko bol rahi thi ki charas ka nasha bhi na piye |
| 82 | life ka matlab kya hai | For those who don't know... He was the guy who created india and it is him now |
| 83 | paise kaise kamau | Mainly ladkio ko(feminist) se hi Paisa mangta hu. |
| 84 | gym kaise start karu | Ye post nhi hai ,isme glt kya hua |
| 85 | girlfriend kaise banau | Mujhe apni gf ka naam mat bata |
| 86 | shaadi karni chahiye | But life toh 10 saal choti hai na |
| 87 | AI insaan ko replace karega kya | I see you are a man of culture as well |
| 88 | crypto me invest karu | Ek min ruke jo itne girte hai |
| 89 | padhai zaroori hai kya | Kyu nhi hoti padhai |

## Why the notebook looked broken — decoding A/B

Same model, same prompts. **Notebook** = temp 0.5, top_p 0.95, NO repetition penalty, FIXED seed 1234 (→ collapses to the model's single mode). **Sane** = temp 0.8, top_p 0.9, rep_penalty 1.3, varied seed.

| USER | notebook decoding (your settings) | sane decoding |
|------|-----------------------------------|---------------|
| hey | "I don't want to be a part of this community""I don't want to be part of this community" | Idk but I think she's getting good wank in this meme tooNhi. Uske papa ne usse bola ki Mai 3 saal se mere pita ke sath hu (ladki hai). Vaha pe ye sab chal rha tha, par mummy mera face leke ni dikha rhi thi isliye kuch nahi hua |
| hi | "I don't want to be a part of this community" | Elon Musk said "I believe in freedom of speech"Aji lund mera!img |
| yo | I mean, it's not like the guy is ugly, he looks good. He's just not good enough for the society. | Can't say about others but I can confirm that this guy was on the other side |
| hello | "I don't want to be a part of this community""I don't want to be part of this community" | Bhai kuch to log hai bhai, ek baar mai apne papa ko message likh ke aaya tha ki mere chacha ji bhot mehnat karte hai... Like literally, like "you've got a big brain" lol and then when I said hi he replied with the most scariest thing ever |
| sup | "you don't know how to take a joke" | She's gonna be fine, don't worry. |
| kaise ho | Vahaan se aaoge to yahi hoga | Thanks Bhaiiiii Ye lo ab upvote |
| who are you | You're a fucking idiot. | Bhai Teri pfp mein bhi mai hi hoon, aur mere dost ka naam abhi bhi hai |
| I'm bored | You're a lonely person | Toxic ho rha h bhai |
| I'm sad | You're a good person bro, take care | Is this a meme or what? This is straight up killing. |
| roast me | I don't like this roast, but I can't help but laugh at this. | I am a gora and I don't like this guy. He's so woke, but he ain't this |
| kya kar raha hai | Saiman ka subreddit hai, normie hai kya | Toh kyu nahi ho raha? |
| good morning | good morning, good night | Good morning, good night |