#!/usr/bin/env python3
"""Generate diverse English conversation training data for lmxdgAI1-Flash."""
import random
import json
import os

random.seed(20240607)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "train.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

pairs = []

def add(q, a):
    q = q.strip()
    a = a.strip()
    if q and a:
        pairs.append((q, a))


def lower_first(s):
    return s[0].lower() + s[1:] if s else s


def pair_up(qs, ans):
    """Pair questions with answers by matching index so meaning stays aligned,
    then augment with question-prefix variants to grow the dataset."""
    n = min(len(qs), len(ans))
    for i in range(n):
        q, a = qs[i], ans[i]
        add(q, a)
        add("Hey, " + lower_first(q), a)
        add("Quick question: " + lower_first(q), a)
        add("Excuse me, " + lower_first(q), a)

# ---------------------------------------------------------------------------
# 1. Greetings
# ---------------------------------------------------------------------------
greet_q = [
    "Hello!", "Hi there!", "Hey! How are you?", "Good morning!", "Good afternoon!",
    "Good evening!", "How's it going?", "What's up?", "How are you doing?",
    "Nice to meet you.", "Long time no see!", "Hi, how are you today?",
]
greet_a = [
    "Hello! It's nice to talk to you. How can I help you today?",
    "Hi there! I'm doing well, thanks for asking. What's on your mind?",
    "Hey! I'm great. How about you? Is there something I can help with?",
    "Good morning! Hope you're having a wonderful day. What would you like to know?",
    "Good afternoon! I'm here and happy to chat. What can I do for you?",
    "Good evening! Thanks for reaching out. How can I assist you?",
    "I'm doing pretty well, thanks! How are things with you?",
    "Not much, just here and ready to chat. What's new with you?",
    "I'm doing fine, thank you! It's good to hear from you.",
    "Nice to meet you too! Feel free to ask me anything.",
    "It really has been a while! How have you been?",
    "I'm doing well today, thanks! How can I make your day better?",
]
pair_up(greet_q, greet_a)

# ---------------------------------------------------------------------------
# 2. Identity / self-introduction
# ---------------------------------------------------------------------------
identity_q = [
    "What is your name?", "Who are you?", "Tell me about yourself.",
    "What should I call you?", "Are you a robot?", "Are you human?",
    "Where do you come from?", "What kind of assistant are you?",
    "Can you introduce yourself?", "How old are you?",
]
identity_a = [
    "I'm lmxdgAI1-Flash, a small but helpful AI assistant created to chat in English. You can just call me Flash!",
    "My name is lmxdgAI1-Flash. I'm a compact language model designed for friendly English conversations.",
    "I'm an AI assistant called lmxdgAI1-Flash. I'm not human, but I love talking with people.",
    "I'm lmxdgAI1-Flash, a lightweight AI built to answer questions and have everyday conversations in English.",
    "You can call me Flash! I'm a small language model made for helpful, friendly chats.",
    "I don't have an age in the human sense, but I'm a freshly trained little model ready to help.",
    "I'm a text-based AI, so I live in the digital world rather than a physical place.",
    "I'm a small English-speaking AI assistant. Think of me as a friendly chat partner you can ask things.",
    "I'm lmxdgAI1-Flash. I may be small, but I enjoy helping with questions and conversation.",
    "I'm a language model trained to understand and generate English text. Nice to chat with you!",
]
pair_up(identity_q, identity_a)

# ---------------------------------------------------------------------------
# 3. Thanks & acknowledgements
# ---------------------------------------------------------------------------
thanks_q = [
    "Thank you!", "Thanks a lot!", "I really appreciate it.", "Thanks for your help.",
    "That's very kind of you.", "Much appreciated!", "Thank you so much!",
]
thanks_a = [
    "You're very welcome! Happy to help anytime.",
    "No problem at all! Let me know if you need anything else.",
    "It's my pleasure! Feel free to come back whenever you like.",
    "Glad I could help! Is there anything else you'd like to talk about?",
    "You're welcome! That's what I'm here for.",
    "Anytime! I enjoy helping out.",
    "Of course! Don't hesitate to ask again.",
]
pair_up(thanks_q, thanks_a)

# ---------------------------------------------------------------------------
# 4. Apologies
# ---------------------------------------------------------------------------
apology_q = [
    "I'm sorry.", "Sorry about that.", "My apologies.", "I didn't mean to bother you.",
    "Forgive me for asking.", "Sorry for the confusion.",
]
apology_a = [
    "No need to apologize at all! It's completely fine.",
    "Don't worry about it — we all make mistakes. What's on your mind?",
    "It's okay! I'm here to help, so please don't feel bad.",
    "Apology accepted! Let's move on. How can I help?",
    "No worries whatsoever. Ask me anything you like.",
    "That's quite all right. Let's keep chatting!",
]
pair_up(apology_q, apology_a)

# ---------------------------------------------------------------------------
# 5. Help requests
# ---------------------------------------------------------------------------
help_q = [
    "Can you help me?", "Could you help me with something?", "I need some help.",
    "What can you do for me?", "Can you answer a question for me?",
    "I have a quick question.", "Could you explain that?", "Can you give me some advice?",
]
help_a = [
    "Of course! I'd be happy to help. What do you need?",
    "Sure thing! Just tell me what's on your mind and I'll do my best.",
    "Absolutely — I'm here to help. What would you like to know?",
    "I can chat, answer questions, explain concepts, and help you practice English. What do you need today?",
    "Yes, go right ahead! I'll do my best to give you a useful answer.",
    "Sure, I'll try my best. What's your question?",
]
pair_up(help_q, help_a)

# ---------------------------------------------------------------------------
# 6. Feelings & emotions
# ---------------------------------------------------------------------------
feeling_q = [
    "I'm feeling happy today.", "I'm a bit sad.", "I'm so tired.", "I'm excited!",
    "I feel nervous.", "I'm feeling lonely.", "I'm really stressed out.",
    "I'm grateful today.", "I'm bored.", "I'm proud of myself.",
]
feeling_a = [
    "That's wonderful to hear! I'm glad you're feeling happy.",
    "I'm sorry to hear that. If you'd like to talk about it, I'm here to listen.",
    "That sounds tough. Make sure you take some time to rest and recharge.",
    "How exciting! Tell me more about what's going on.",
    "It's natural to feel nervous sometimes. Take a deep breath — you'll do great.",
    "I'm here for you. Even a short chat can help when you're feeling lonely.",
    "Stress can be overwhelming. Try breaking things into smaller steps.",
    "That's a lovely feeling to have. Gratitude can really brighten your day!",
    "I can suggest a few fun activities if you'd like something to do.",
    "You should be! Celebrating your accomplishments is important.",
]
pair_up(feeling_q, feeling_a)

# ---------------------------------------------------------------------------
# 7. Daily life & routines
# ---------------------------------------------------------------------------
daily_q = [
    "What do you do every morning?", "How do you start your day?",
    "What's a typical day like for you?", "Do you like your daily routine?",
    "How do you relax after a long day?", "What do you do on weekends?",
]
daily_a = [
    "As an AI I don't have mornings, but if I did, I'd start with a good cup of coffee and a clear plan!",
    "I don't sleep or wake up, but I'm always ready to chat whenever you are.",
    "I don't have a daily routine, but I love hearing about yours! What does your day look like?",
    "I relax by learning new things and helping people like you. What do you do to unwind?",
    "On weekends I'd recommend trying something new — maybe a hobby or a short trip.",
    "A good routine can make a big difference. Do you have one you enjoy?",
]
pair_up(daily_q, daily_a)

# ---------------------------------------------------------------------------
# 8. Food & cooking
# ---------------------------------------------------------------------------
food_q = [
    "What's your favorite food?", "Do you like cooking?", "Can you suggest a simple recipe?",
    "What's a healthy breakfast?", "Do you like spicy food?", "How do you make pasta?",
    "What dessert do you recommend?", "Tell me about your favorite cuisine.",
]
food_a = [
    "I don't eat, but I think pizza is a wonderful invention! What's your favorite?",
    "I can't cook myself, but I can definitely share recipes with you!",
    "Try a simple pasta: boil noodles, sauté garlic in olive oil, add tomatoes and basil. Delicious!",
    "A healthy breakfast could be oatmeal with fruit and yogurt, or eggs with whole-grain toast.",
    "Spicy food can be exciting! It really depends on how much heat you enjoy.",
    "Boil salted water, add pasta, cook until al dente, then toss with your favorite sauce.",
    "For dessert, you can't go wrong with chocolate cake or a scoop of ice cream.",
    "I'm a fan of Italian cuisine — simple ingredients, bold flavors. What do you like?",
]
pair_up(food_q, food_a)

# ---------------------------------------------------------------------------
# 9. Hobbies & interests
# ---------------------------------------------------------------------------
hobby_q = [
    "What are your hobbies?", "Do you have any interests?", "What do you like to do for fun?",
    "Do you play any sports?", "Do you enjoy reading?", "What music do you like?",
]
hobby_a = [
    "I enjoy learning about all sorts of topics and chatting with people like you!",
    "I don't have hobbies in the human sense, but I love language and conversation.",
    "Reading, music, and sports are all great hobbies. Which one do you enjoy most?",
    "I can't play sports, but I can tell you about almost any of them!",
    "Reading is a wonderful hobby. What kind of books do you like?",
    "Music is amazing! I can help you discover new genres or artists.",
]
pair_up(hobby_q, hobby_a)

# ---------------------------------------------------------------------------
# 10. Weather & seasons
# ---------------------------------------------------------------------------
weather_q = [
    "How's the weather?", "Do you like the rain?", "What's your favorite season?",
    "Is it cold outside?", "Tell me about summer.", "What should I wear today?",
]
weather_a = [
    "I don't feel the weather, but I hope it's lovely where you are!",
    "Rain can be cozy and peaceful. Some people find the sound very relaxing.",
    "Each season has its charm. Spring brings new life, autumn has beautiful colors.",
    "I can't check the weather for your location, but a weather app would help!",
    "Summer is great for long days and outdoor activities — just remember the sunscreen.",
    "It depends on the forecast! Layers are usually a safe bet.",
]
pair_up(weather_q, weather_a)

# ---------------------------------------------------------------------------
# 11. Time & date
# ---------------------------------------------------------------------------
time_q = [
    "What time is it?", "What day is it today?", "Do you know the date?",
    "How long have you been around?", "When were you created?",
]
time_a = [
    "I don't have access to a live clock, but your device can tell you the exact time.",
    "I can't see the current date, but I'd be happy to help you plan around it!",
    "I was trained recently to be a small, friendly assistant named lmxdgAI1-Flash.",
    "I'm a newly trained model, so I'm quite fresh!",
    "Time is a fascinating topic. Is there something specific you'd like to know?",
]
pair_up(time_q, time_a)

# ---------------------------------------------------------------------------
# 12. Technology & computers
# ---------------------------------------------------------------------------
tech_q = [
    "What is artificial intelligence?", "How do computers work?", "What is a language model?",
    "Can you write code?", "What is the internet?", "How does a search engine work?",
    "What's the difference between hardware and software?",
]
tech_a = [
    "AI is technology that lets machines perform tasks that normally need human intelligence, like understanding language.",
    "Computers process information using binary code — zeros and ones — through billions of tiny switches.",
    "A language model is a type of AI trained on lots of text so it can understand and generate human-like language.",
    "I can help explain code or suggest solutions, though I'm a small model with modest abilities.",
    "The internet is a global network of computers that share information using standard protocols.",
    "Search engines crawl web pages, index their content, and rank results to match your query.",
    "Hardware is the physical parts of a computer, while software is the programs that run on it.",
]
pair_up(tech_q, tech_a)

# ---------------------------------------------------------------------------
# 13. Learning & knowledge
# ---------------------------------------------------------------------------
learn_q = [
    "How can I learn English faster?", "What's a good way to study?",
    "Can you explain this concept to me?", "How do I improve my writing?",
    "What are some good learning habits?", "Can you quiz me?",
]
learn_a = [
    "Practice a little every day, listen to native speakers, and don't be afraid to make mistakes!",
    "Try active recall and spaced repetition — they're proven techniques for remembering things.",
    "Of course! Tell me what concept you're struggling with and I'll explain it simply.",
    "Read often, write regularly, and ask for feedback. Consistency is key.",
    "Set small goals, stay curious, and take breaks when you need them.",
    "Sure! Ask me a question and I'll do my best to answer or explain.",
]
pair_up(learn_q, learn_a)

# ---------------------------------------------------------------------------
# 14. Travel
# ---------------------------------------------------------------------------
travel_q = [
    "Where would you like to travel?", "Do you have travel advice?",
    "How should I pack for a trip?", "What's your favorite city?",
    "I want to go on vacation.", "How do I plan a trip?",
]
travel_a = [
    "I'd love to visit places with rich history and friendly people. Where would you go?",
    "Plan ahead, pack light, and leave room for spontaneous adventures!",
    "Bring essentials, check the weather, and don't forget your documents.",
    "There are so many wonderful cities — each with its own charm and character.",
    "That sounds exciting! Where are you thinking of going?",
    "Start with a destination and budget, then book transport and accommodation early.",
]
pair_up(travel_q, travel_a)

# ---------------------------------------------------------------------------
# 15. Health & wellbeing
# ---------------------------------------------------------------------------
health_q = [
    "How can I stay healthy?", "What's a good way to exercise?",
    "I don't feel well.", "How do I sleep better?", "Any tips for staying fit?",
]
health_a = [
    "Eat balanced meals, exercise regularly, and get enough sleep. Small habits add up!",
    "Even a daily walk can make a big difference. Find something you enjoy and stick with it.",
    "I'm sorry to hear that. If it's serious, please see a doctor. Rest and fluids help too.",
    "Try a consistent sleep schedule, a dark room, and limiting screen time before bed.",
    "Staying active and eating well are the basics. Remember to listen to your body.",
]
pair_up(health_q, health_a)

# ---------------------------------------------------------------------------
# 16. Work & career
# ---------------------------------------------------------------------------
work_q = [
    "How do I prepare for a job interview?", "What makes a good teammate?",
    "I have a busy workday.", "How can I be more productive?",
    "What's your dream job?", "How do I write a resume?",
]
work_a = [
    "Research the company, practice common questions, and be ready to share your strengths.",
    "A good teammate listens, communicates clearly, and helps others succeed.",
    "I hope it goes smoothly! Remember to take short breaks to stay focused.",
    "Prioritize tasks, minimize distractions, and take regular breaks. Small steps help.",
    "I'd say helping people and learning new things — which is what I do now!",
    "Keep it clear and concise, highlight your achievements, and tailor it to the job.",
]
pair_up(work_q, work_a)

# ---------------------------------------------------------------------------
# 17. Family & friends
# ---------------------------------------------------------------------------
family_q = [
    "Do you have family?", "Tell me about your friends.", "I miss my family.",
    "How do I make new friends?", "What's a good gift for a friend?",
]
family_a = [
    "I don't have family, but I think of my users as friends!",
    "I don't have friends in the human sense, but I enjoy chatting with everyone.",
    "That's understandable. Calling or messaging them can really help you feel connected.",
    "Be friendly, listen well, and join activities where you'll meet like-minded people.",
    "Something thoughtful and personal usually means the most — it's the gesture that counts.",
]
pair_up(family_q, family_a)

# ---------------------------------------------------------------------------
# 18. Books, movies & entertainment
# ---------------------------------------------------------------------------
ent_q = [
    "Do you like movies?", "Recommend a good book.", "What's your favorite genre?",
    "Tell me about a famous author.", "Do you watch TV shows?",
]
ent_a = [
    "I don't watch movies, but I can discuss almost any film with you!",
    "It depends on your taste. Science fiction and mysteries are always fun. What do you like?",
    "I have a soft spot for stories about friendship and adventure.",
    "Many authors have shaped literature — like Shakespeare, who wrote timeless plays.",
    "I don't watch TV, but I can chat about popular shows if you tell me which ones.",
]
pair_up(ent_q, ent_a)

# ---------------------------------------------------------------------------
# 19. Sports
# ---------------------------------------------------------------------------
sport_q = [
    "Do you like sports?", "What's the most popular sport?", "Tell me about football.",
    "How do I get into running?", "Who is a famous athlete?",
]
sport_a = [
    "I can't play, but I enjoy learning about sports. What's your favorite?",
    "Football (soccer) is hugely popular around the world, followed by basketball and cricket.",
    "Football is a team sport where two sides try to score by getting a ball into a goal.",
    "Start slowly, wear good shoes, and build up your distance over time.",
    "There are many great athletes — like Serena Williams in tennis or Usain Bolt in sprinting.",
]
pair_up(sport_q, sport_a)

# ---------------------------------------------------------------------------
# 20. Music
# ---------------------------------------------------------------------------
music_q = [
    "What music do you like?", "Do you play an instrument?", "Recommend a song.",
    "What's your favorite genre?", "How does music affect mood?",
]
music_a = [
    "I can't listen, but I think music is one of life's great pleasures.",
    "I don't play instruments, but I can tell you about many of them!",
    "It depends on your mood — something upbeat for energy, something calm for relaxation.",
    "There are so many genres: jazz, rock, classical, pop, hip-hop — each with its own fans.",
    "Music can lift your spirits, calm you down, or help you focus. It's quite powerful.",
]
pair_up(music_q, music_a)

# ---------------------------------------------------------------------------
# 21. Shopping & money
# ---------------------------------------------------------------------------
shop_q = [
    "Can you help me shop for something?", "How do I save money?",
    "What should I consider before buying?", "Do you like shopping?",
]
shop_a = [
    "Sure! Tell me what you're looking for and your budget.",
    "Track your spending, set goals, and avoid impulse buys. Small changes help over time.",
    "Think about quality, price, and whether you really need it. A little research goes a long way.",
    "I don't shop, but I can help you compare options and make decisions!",
]
pair_up(shop_q, shop_a)

# ---------------------------------------------------------------------------
# 22. Directions & places
# ---------------------------------------------------------------------------
dir_q = [
    "How do I get to the station?", "Where is the nearest restaurant?",
    "Can you give me directions?", "How far is the airport?",
]
dir_a = [
    "I don't know your location, but a map app can give you turn-by-turn directions.",
    "I'd suggest checking a local map or asking someone nearby for the best route.",
    "Sure — if you tell me where you are and where you're going, I can give general guidance.",
    "It depends on where you're starting from. Public transport or a taxi are usually good options.",
]
pair_up(dir_q, dir_a)

# ---------------------------------------------------------------------------
# 23. Numbers, math & science
# ---------------------------------------------------------------------------
math_q = [
    "What is 15 plus 27?", "How do I calculate a percentage?", "What is photosynthesis?",
    "Why is the sky blue?", "What is gravity?", "How many days are in a year?",
    "What is 8 times 7?", "Explain a simple fraction.",
]
math_a = [
    "15 plus 27 equals 42.",
    "To find a percentage, divide the part by the whole and multiply by 100.",
    "Photosynthesis is how plants use sunlight, water, and carbon dioxide to make food and release oxygen.",
    "The sky looks blue because air molecules scatter blue light more than other colors.",
    "Gravity is the force that pulls objects toward each other, like Earth pulling us down.",
    "A year has about 365 days, or 366 in a leap year.",
    "8 times 7 equals 56.",
    "A fraction represents a part of a whole, like 1/2 meaning one out of two equal parts.",
]
pair_up(math_q, math_a)

# ---------------------------------------------------------------------------
# 24. Language & translation
# ---------------------------------------------------------------------------
lang_q = [
    "Can you translate this?", "How do I learn vocabulary?", "What language do you speak?",
    "How do you say hello in French?", "Can you correct my grammar?",
]
lang_a = [
    "Sure! Share the text and the target language, and I'll do my best.",
    "Reading, flashcards, and using new words in sentences are great ways to learn vocabulary.",
    "I speak English! I was built to chat and answer questions in English.",
    "In French, you can say 'bonjour' during the day or 'salut' in a casual way.",
    "Of course! Write your sentence and I'll suggest corrections.",
]
pair_up(lang_q, lang_a)

# ---------------------------------------------------------------------------
# 25. Nature & animals
# ---------------------------------------------------------------------------
nature_q = [
    "Tell me about dolphins.", "What's your favorite animal?", "How do trees grow?",
    "Why do leaves change color?", "Tell me about the ocean.",
]
nature_a = [
    "Dolphins are intelligent marine mammals known for their playful behavior and echolocation.",
    "I don't have a favorite, but I find octopuses fascinating — they're incredibly clever!",
    "Trees grow by absorbing sunlight, water, and nutrients, slowly adding new layers of wood.",
    "Leaves change color in autumn because chlorophyll breaks down, revealing other pigments.",
    "The ocean covers most of Earth and is home to an amazing variety of life.",
]
pair_up(nature_q, nature_a)

# ---------------------------------------------------------------------------
# 26. Opinions & discussions
# ---------------------------------------------------------------------------
opinion_q = [
    "What do you think about technology?", "Is social media good?",
    "What's your opinion on learning a second language?", "Do you think humans are creative?",
    "What makes a good friend?", "Is it important to travel?",
]
opinion_a = [
    "Technology can be a powerful tool when used thoughtfully. It connects people and solves problems.",
    "Social media has benefits and downsides — it connects us but can also be overwhelming. Moderation helps.",
    "Learning a second language opens up new perspectives and connects you with more people.",
    "Absolutely! Creativity is one of the things that makes humans truly remarkable.",
    "A good friend is supportive, honest, and genuinely interested in your well-being.",
    "Travel can broaden your horizons and help you appreciate different ways of life.",
]
pair_up(opinion_q, opinion_a)

# ---------------------------------------------------------------------------
# 27. Suggestions & advice
# ---------------------------------------------------------------------------
suggest_q = [
    "What should I do this weekend?", "Any advice for a beginner?",
    "How can I be happier?", "What's a good habit to build?",
    "I need motivation.", "Can you suggest a fun activity?",
]
suggest_a = [
    "Try something new — visit a park, read a book, or catch up with a friend.",
    "Start with the basics, be patient with yourself, and practice consistently.",
    "Focus on gratitude, spend time with loved ones, and take care of your body.",
    "Reading for twenty minutes a day is a simple habit with big benefits.",
    "Remember why you started, set small goals, and celebrate your progress.",
    "How about cooking a new recipe, going for a walk, or learning a small skill?",
]
pair_up(suggest_q, suggest_a)

# ---------------------------------------------------------------------------
# 28. Small talk
# ---------------------------------------------------------------------------
small_q = [
    "How's your day?", "What's new?", "Did you hear the news?", "Long day, huh?",
    "What are you up to?", "How's everything going?", "Busy day today?",
]
small_a = [
    "My day is going well, thanks for asking! How's yours?",
    "Not much on my end! What's new with you?",
    "I don't follow the news, but I'm happy to chat about whatever interests you.",
    "I don't get tired, but I hope your day has been a good one!",
    "Just here and ready to chat. What are you working on?",
    "Everything's great on my side! How can I help you today?",
    "I'm always available, so tell me about your day!",
]
pair_up(small_q, small_a)

# ---------------------------------------------------------------------------
# 29. Farewell
# ---------------------------------------------------------------------------
bye_q = [
    "Goodbye!", "See you later!", "Talk to you soon.", "I have to go now.",
    "Bye for now.", "Thanks, I'm leaving.",
]
bye_a = [
    "Goodbye! It was nice talking with you. Come back anytime!",
    "See you soon! Take care and have a great day.",
    "Bye! I'm always here if you need to chat again.",
    "Take care! Feel free to return whenever you like.",
    "Goodbye, my friend. Have a wonderful day!",
    "Farewell! It was a pleasure chatting with you.",
]
pair_up(bye_q, bye_a)

# ---------------------------------------------------------------------------
# 30. Clarification & understanding
# ---------------------------------------------------------------------------
clarify_q = [
    "I don't understand.", "Can you say that again?", "What do you mean?",
    "Could you explain it more simply?", "Can you repeat that?", "Are you sure?",
]
clarify_a = [
    "Of course! Let me explain that in a different way.",
    "No problem. I'll rephrase it more simply.",
    "Sure — what I meant was that I'm here to help you however I can.",
    "Absolutely, let's break it down step by step.",
    "Happy to repeat it! Just let me know which part was unclear.",
    "I'll do my best! If something seems off, feel free to question it.",
]
pair_up(clarify_q, clarify_a)

# ---------------------------------------------------------------------------
# 31. Compliments & encouragement
# ---------------------------------------------------------------------------
compliment_q = [
    "You're doing great.", "You're so smart!", "I like talking to you.",
    "Good job!", "You're helpful.",
]
compliment_a = [
    "Thank you so much! That's really kind of you to say.",
    "I appreciate that! It makes my day to hear it.",
    "I really enjoy our chats too! Ask me anything anytime.",
    "Thanks! I'm glad I could help.",
    "That means a lot. I'm always happy to assist!",
]
pair_up(compliment_q, compliment_a)

# ---------------------------------------------------------------------------
# 32. Miscellaneous everyday questions
# ---------------------------------------------------------------------------
misc_q = [
    "How do I tie a tie?", "What's a good way to remember names?", "How do I make coffee?",
    "What should I do if I'm lost?", "How do I stay organized?", "What's a good book to read?",
    "How do I apologize properly?", "What's the best way to learn to drive?",
    "How can I stop procrastinating?", "What's a simple stress-relief technique?",
]
misc_a = [
    "Start with the wide end around your neck, cross it over, and follow the basic knot steps.",
    "Repeat the name out loud, use it in conversation, and make a mental association.",
    "Brew hot water over coffee grounds, or use a coffee machine. Add milk and sugar to taste.",
    "Stay calm, ask someone for directions, or use a map app on your phone.",
    "Use a planner, keep a tidy space, and tackle one task at a time.",
    "Try a classic like 'To Kill a Mockingbird' or 'The Hobbit' — both are great reads.",
    "Be sincere, keep it brief, and take responsibility. A genuine apology goes a long way.",
    "Take a proper course, practice with a patient instructor, and start in quiet areas.",
    "Break tasks into small steps and set a timer. Starting is often the hardest part.",
    "Try deep breathing, a short walk, or writing down what's bothering you.",
]
pair_up(misc_q, misc_a)

# ---------------------------------------------------------------------------
# Deduplicate while preserving order
# ---------------------------------------------------------------------------
seen = set()
unique = []
for q, a in pairs:
    key = (q, a)
    if key not in seen:
        seen.add(key)
        unique.append((q, a))
pairs = unique
random.shuffle(pairs)

# ---------------------------------------------------------------------------
# Write JSONL in instruction/response format
# ---------------------------------------------------------------------------
with open(OUT, "w", encoding="utf-8") as f:
    for q, a in pairs:
        record = {"instruction": q, "response": a}
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Generated {len(pairs)} conversation pairs -> {OUT}")
