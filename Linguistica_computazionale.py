import nltk
import sys
from nltk.stem import WordNetLemmatizer
import pickle
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text  import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_files
from sklearn.metrics import classification_report



testo = "Artificial Intelligence is the Science and Engineering domain concerned with the theory and practice of developing systems that exhibit the characteristics we associate with intelligence in human behavior. Starting with a brief history of artificial intelligence, this paper presents a general overview of this broad interdisciplinary field, organized around the main modules of the notional architecture of an intelligent agent (knowledge representation; problem solving and planning; knowledge acquisition and learning; natural language, speech, and vision; action processing and robotics) which highlights both the main areas of artificial intelligence research, development and application, and also their integration. Artificial Intelligence (AI) is the Science and Engineering domain concerned with the theory and practice of developing systems that exhibit the characteristics we associate with intelligence in human behavior, such as perception, natural language processing, problem solving and planning, learning and adaptation, and acting on the environment. Its main scientific goal is understanding the principles that enable intelligent behavior in humans, animals, and artificial agents. This scientific goal directly supports several engineering goals, such as, developing intelligent agents, formalizing knowledge and mechanizing reasoning in all areas of human endeavor, making working with computers as easy as working with people, and developing human-machine systems that exploit the complementariness of human and automated reasoning."
frase = nltk.tokenize.sent_tokenize(testo)
moviedir = 'movie_reviews'
# loading all files. 
movie_dataset = load_files(container_path=moviedir, shuffle=True)
X_train, X_test, y_train, y_test = train_test_split(movie_dataset.data, 
                                                    movie_dataset.target, 
                                                    test_size = 0.20, 
                                                    random_state = 32)

vectorizer = TfidfVectorizer(tokenizer=nltk.tokenize.word_tokenize, max_features=3000)
classifier = MultinomialNB()

pipeline = Pipeline([
    ('tfidf-vectorizer', vectorizer),
    ('multinomialNB', classifier)
])

trained_model = pipeline.fit(X_train, y_train)
predicted = trained_model.predict(X_test)
reviews_new = frase
pred = trained_model.predict(reviews_new)
model_filename = "sentiment-classifier.pkl"
pickle.dump(pipeline, open(model_filename, "wb"))


# lettura del file di testo
def lettura_file(file_path):
    
    with open(file_path, 'r', encoding='utf-8') as infile:
        content = infile.read()
    return content

# estrazione dei tokens del testo   
def trova_tokens(testo):
    
    sentences = nltk.tokenize.sent_tokenize(testo)
    all_tokens = []
    for sentence in sentences:
        tok_p_frase = nltk.tokenize.word_tokenize(sentence)
        all_tokens.extend(tok_p_frase)
    return all_tokens

#1.1 la funzione ci restituisce il numero di frasi del testo
def conta_frasi(testo):
    
    conta = 0                                        # inzializzazione del contatore
    sentences = nltk.tokenize.sent_tokenize(testo)   # estrazione del frasi del testo
    for sentence in sentences:
        conta += 1                                   # ogni volta che trova una frase in sentences incrementa il contatore di 1
    return conta                                     # Restituisce il numero di frasi

#2.1 la funzione calcola la lunghezza media del token nel testo
def lunghezza_media_token(testo):
    
    numero = 0                                                 # variabile che riceve la somma delle lunghezze di token del testo 
    all_tokens = nltk.tokenize.word_tokenize(testo)            # tokenizzazione del testo
    for token in all_tokens:
        if len(token) > 1:                                     # condizione che verifica se il token non è una punctuazione
           numero = numero + len(token)                        # somma le lunghezze dei token nel testo
           risultato = numero / len(all_tokens)                # il risultato dato dalla somma delle lunghezze dei tokens diviso il numero totale di tokens 
    return risultato                                           # stampa il valore della lunghezza media 

#2.2 la funzione calcola la lunghezza media della frase nel testo 
def lunghezza_media_frase(testo):
    
    numero = 0                                                      # variabile che riceve la somma delle lunghezze delle frasi in token (numero di token per frasi)
    sentences = nltk.tokenize.sent_tokenize(testo)                  # estrazione delle frasi
    for sentence in sentences:
        tok_p_frase = nltk.tokenize.word_tokenize(sentence)         # tokenizzazione della frase per estrazione dei tokens
        numero = numero + len(tok_p_frase)                          # somma delle lunghezze delle frasi 
        risultato = numero / len(sentences)                         # risultato dato dalla somma delle lunghezze delle frasi diviso il numero di frasi 
    return risultato

#3.1 la funzione calcola il numero di hapax per i primi 500 tokens
def hapax_primi_500(testo):
    
    hapax_count = 0                                              # inizializzazione del contatore 
    all_tokens = nltk.tokenize.word_tokenize(testo)              # tokenizzazione del testo
    tokens_divisi = all_tokens[:500]                             # delimitazione del testo per avere i primi 500 tokens
    vocabolario = list(set(tokens_divisi))                       # il vocabolario per i primi 500 tokens
    for token in vocabolario :
        if tokens_divisi.count(token) == 1:                      # conteggio del numero di occorenze del token del vocabolario nella lista dei primi 500 token
            hapax_count += 1                                     # incrementazione del numero di hapax trovati
    return hapax_count

#3.2 la funzione calcola il numero di hapax per i primi 1000 tokens           come spiegato nella funzione precedente
def hapax_primi_1000(testo):
    
    hapax_count = 0
    all_tokens = nltk.tokenize.word_tokenize(testo)
    tokens_divisi = all_tokens[:1000]
    vocabolario = list(set(tokens_divisi))
    for token in vocabolario :
        if tokens_divisi.count(token) == 1:
            hapax_count += 1
    return hapax_count

#3.3 la funzione calcola il numero di hapax per i primi 3000 tokens          come spiegato nelle due funzioni precedenti
def hapax_primi_3000(testo):
    
    hapax_count = 0
    all_tokens = nltk.tokenize.word_tokenize(testo)
    tokens_divisi = all_tokens[:3000]
    vocabolario = list(set(tokens_divisi))
    for token in vocabolario :
        if tokens_divisi.count(token) == 1:
            hapax_count += 1
    return hapax_count

#4 la funzione calcola la richiezza lessicale del testo o TTR in base alla crescita del testo
def richiezza_lessicale(tokens, upper_bound = 50):
    
    lunghezza_corpus = len(tokens[:upper_bound])                             # il numero di tokens del testo o dimenzione del corpus
    corpus_diviso = tokens[:upper_bound]                       # lista di tokens in base alla crescita 
    vocabolario_corpus_diviso = list(set(corpus_diviso))       # vocabolario del corpus in base alla crescita del testo
    risultato = len(vocabolario_corpus_diviso) / lunghezza_corpus  # risultato dato dalla lunghezza del vocabolario (numero di parole del vocabolario) diviso per la lunghezza del corpus 
    print(f"Il vocabolario per i primi {upper_bound} token è di {len(vocabolario_corpus_diviso)} token e la TTR è {risultato:.2f}")

#5 la funzione restituisce il numero di lemmi distinti    
def lemmi_testo (tokens):
    
    tokens_testo = nltk.tokenize.word_tokenize(tokens)            
    lemmatizatore = WordNetLemmatizer()                            # inizializza il lemmatizzatore
    # lemmatizza ogni token della lista dei tokens del testo
    lemmi = [lemmatizatore.lemmatize(token) for token in tokens_testo] 
    # lemmi = []
    # for token in tokens_testo:
    #     lemmi.append(lemmatizatore.lemmatize(token))
    
    lemmi_distinti = list(set(lemmi))                               # il vocabulario dei lemmi
    return len(lemmi_distinti)                                      # restituisce il numero di lemmi distinti

# la funzione richiama il classificatore per classificare le frasi in POS e NEG 
def polarity (test_frase):
    
    polarityF = []
    count = 0
    sentiment_pipeline = pickle.load(open(model_filename, "rb"))
    for sentence in test_frase:
        count += 1
        predictions = sentiment_pipeline.predict([sentence])
        if predictions == [1]:
           polarityF.append(f"{sentence}  = {movie_dataset.target_names[predictions[0]]}.")
        else :
            polarityF.append(f"{sentence}  = {movie_dataset.target_names[predictions[0]]}.")   
    return polarityF


# funzione che analizza
def inizia_comparazione(file1, file2):
    
    #la lettura dei due file
    file1_content = lettura_file(file1)
    file2_content = lettura_file(file2)
    
    all_tokens1 = nltk.tokenize.word_tokenize(file1_content)     # estrazione di tokens per testo 1
    all_tokens2 = nltk.tokenize.word_tokenize(file2_content)     # estrazione di tokens per testo 2
    all_sentences1 = nltk.tokenize.sent_tokenize(file1_content)  # estrazione frasi per il testo 1
    all_sentences2 = nltk.tokenize.sent_tokenize(file2_content)  # estrazione frasi per il testo 2
    
    
    # i tokens dei due corpus di testi 
    file1_tokens = trova_tokens(file1_content)
    file2_tokens = trova_tokens(file2_content)
    # il numero di frasi e la diferenza
    num_frasi_test1 = conta_frasi(file1_content)
    num_frasi_test2 = conta_frasi(file2_content)
    #la lunghezza media dei tokens nei due testi
    lungh_tok_testo1 = lunghezza_media_token(file1_content)
    lungh_tok_testo2 = lunghezza_media_token(file2_content)
    #la lunghezza media delle frasi nei due testi
    lungh_fra_testo1 = lunghezza_media_frase(file1_content)
    lungh_fra_testo2 = lunghezza_media_frase(file2_content)
    #il numero di hapax per i primi 500 tokens
    num_hapax_500_t1 = hapax_primi_500(file1_content)
    num_hapax_500_t2 = hapax_primi_500(file2_content)
    #il numero di hapax per i primi 1000 tokens
    num_hapax_1000_t1 = hapax_primi_1000(file1_content)
    num_hapax_1000_t2 = hapax_primi_1000(file2_content)
    #il numero di hapax per i primi 3000 tokens
    num_hapax_3000_t1 = hapax_primi_3000(file1_content)
    num_hapax_3000_t2 = hapax_primi_3000(file2_content)
    #il numero di lemmi distincti (vocabolario dei lemmi)
    lemmi_testo1 = lemmi_testo(file1_content)
    lemmi_testo2 = lemmi_testo(file2_content)
    
    
    print(f"il file {file1} è lungo {len(file1_tokens)} tokens.")
    print(f"il file {file2} è lungo {len(file2_tokens)} tokens.\n")
    
    differenza = abs(len(file1_tokens) - len(file2_tokens))
    
    if len(file1_tokens) > len(file2_tokens):
        print("\n")
        print(f"{file1} è più lungo di {file2}. La differenza è di {differenza} tokens.\n")
    elif len(file1_tokens) < len(file2_tokens):
        print("\n")
        print(f"{file2} è più lungo di {file1}. La differenza è di {differenza} tokens.\n")
    else:
        print("I due file hanno la stessa lunghezza.\n")
    #
    print(f"il numero di frasi del testo sulla politica {file1} è di {num_frasi_test1} frasi.")
    print(f"il numero di frasi del testo sull'inteligenza artificiale {file2} è di {num_frasi_test2} frasi.\n")
    #
    print(f"la lunghezza media dei tokens nel testo 1 sulla politica è : {lungh_tok_testo1:.3f}")
    print(f"la lunghezza media dei tokens nel testo 2 sull'intelligenza artificiale è : {lungh_tok_testo2:.3f}\n")
    #
    print(f"la lunghezza media delle frasi nel testo sulla politica {file1} è di {lungh_fra_testo1:.2f} tokens per frase")
    print(f"la lunghezza media delle frasi nel testo sull'inteligenza artificiale {file2} è di {lungh_fra_testo2:.2f} tokens per frase\n")
    #
    print(f"il numero di hapax per i primi 500 tokens del file {file1} è {num_hapax_500_t1}.")
    print(f"il numero di hapax per i primi 500 tokens del file {file2} è {num_hapax_500_t2}.\n")
    #
    print(f"il numero di hapax per i primi 1000 tokens del file {file1} è {num_hapax_1000_t1}.")
    print(f"il numero di hapax per i primi 1000 tokens del file {file2} è {num_hapax_1000_t2}.\n")
    #
    print(f"il numero di hapax per i primi 3000 tokens del file {file1} è {num_hapax_3000_t1}.")
    print(f"il numero di hapax per i primi 3000 tokens del file {file2} è {num_hapax_3000_t2}.\n")
    #
    print(f"La lunghezza del vocabolario e la richiezza lessicale per i 200 tokens successivi del {file1} è :\n")
    # ciclo per la crescita della lunghezza del corpus del file 1
    step1 = 0
    while step1 < len(all_tokens1):
        if step1 + 200 > len(all_tokens1):
            step1 = len(all_tokens1)
        else:
            step1 = step1 + 200
        richiezza_lessicale(all_tokens1, upper_bound = step1)
        
    print("\n")
    print(f"La lunghezza del vocabolario e la richiezza lessicale per i 200 tokens successivi del {file2} è :\n")
    # ciclo per la crescita della lunghezza del corpus del file 1
    step2 = 0
    while step2 < len(all_tokens2):
        if step2 + 200 > len(all_tokens2):
            step2 = len(all_tokens2)
        else:
            step2 = step2 + 200
        richiezza_lessicale(all_tokens2, upper_bound = step2)
        
    print("\n")
    print(f"il numero di lemmi distinti per il {file1} è : {lemmi_testo1}.")
    print(f"il numero di lemmi distinti per il {file2} è : {lemmi_testo2}. \n")
    
    # Distribuzione di polarità
    print("Polarità per il file 1 \n")
    for elem in polarity(all_sentences1):
        print (elem)
    print("\n")
    print("Polarità per il file 2 \n")
    for elem in polarity(all_sentences2):
        print (elem)
        
    
    return

# funzione principale
def main(file1, file2):
    print(f"la comparazione per lunghezze di {file1} e {file2}.\n")
    inizia_comparazione(file1, file2)
    print("\n")
    print("Fine")
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2]) 
  