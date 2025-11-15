import string
from nltk.corpus import stopwords
from nltk import word_tokenize
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import nltk
from nltk.probability import FreqDist
import pymorphy3

morph = pymorphy3.MorphAnalyzer()

nltk.download('stopwords')
nltk.download('punkt_tab')

with open('red_hook.txt', 'r', encoding='utf-8') as f:
    text = f.read()

text = text.lower()

spec_chars = string.punctuation + '\n\xa0«»\t—…“”'
def remove_chars_from_text(text, chars):
    return "".join([ch for ch in text if ch not in chars])

text = remove_chars_from_text(text, spec_chars)
text = remove_chars_from_text(text, string.digits)

text_tokens = word_tokenize(text)

def lemmatize_tokens(tokens):
    lemmas = []
    for token in tokens:
        if len(token) < 2:
            continue
            
        parsed = morph.parse(token)[0]
        lemma = parsed.normal_form
        
        if len(lemma) > 2:
            lemmas.append(lemma)
    
    return lemmas

def stem_tokens(tokens):
    stems = []
    for token in tokens:
        if len(token) < 2:
            continue
            
        parsed = morph.parse(token)[0]
        stem = parsed.normal_form        
        if len(stem) > 2:
            stems.append(stem)
    
    return stems

lemmatized_tokens = lemmatize_tokens(text_tokens)

#  стоп-слова для Лавкрафта
russian_stopwords = stopwords.words("russian")
russian_stopwords.extend([
    'этот', 'эта', 'это', 'эти', 'этим', 'этот', 'такой', 'какой', 'который', 'которые','которая','которыми','которой', 'которое', 'которых',
    'какой-то', 'некий', 'некто', 'нечто', 'свой', 'сам', 'всей', 'все', 'своим', 'своих', 'своего',
    'каждый', 'любой', 'иной', 'другой', 'самый', 'самые', 'целиком',
    
    'или', 'ли', 'бы', 'б', 'же', 'ведь', 'вон', 'вот', 'мол', 'дескать',
    'под', 'над', 'перед', 'около', 'возле', 'мимо', 'среди', 'между',
    'через', 'сквозь', 'потом', 'затем', 'пока', 'когда', 'если', 'хотя',
    
    'теперь', 'сейчас', 'тут', 'там', 'здесь', 'вдруг', 'уже', 'еще', 'те', 
    'опять', 'снова', 'прямо', 'почти', 'совсем', 'весь', 'всё', 'ещё',
    
    'быть', 'являться', 'казаться', 'стать', 'становиться', 'оказаться',
    'мочь', 'хотеть', 'видеть', 'смотреть', 'знать', 'понимать', 'думать', 'сказать', 'пойти', 'ходить', 'лежать', 'стоять', 'сидеть',
    
    'очень', 'совершенно', 'весьма', 'довольно', 'слишком', 'особенно',
    'именно', 'только', 'лишь', 'исключительно', 'просто', 'точно',
    
    'казалось', 'вероятно', 'очевидно', 'несомненно', 'конечно', 'возможно', 'однако',
    'примерно', 'примерно', 'нечто', 'некто', 'некий'
])

filtered_tokens = [token for token in lemmatized_tokens if token not in russian_stopwords]

print(f"После лемматизации и фильтрации: {len(filtered_tokens)} токенов")

text_raw = " ".join(filtered_tokens)
wordcloud = WordCloud(
    width=800,
    height=400,
    background_color='white',
    colormap='viridis',
    max_words=100
).generate(text_raw)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Облако слов (с лемматизацией)', fontsize=14)
plt.show()

fdist = FreqDist(filtered_tokens)
print("10 самых частых слов после лемматизации:")
print(fdist.most_common(10))

