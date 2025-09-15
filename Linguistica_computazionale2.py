import nltk
import math
import sys
from nltk import FreqDist, ngrams
from collections import Counter

# il contenuto del file in input
def get_content(file_path):
    
    with open(file_path, 'r',encoding='utf-8') as infile:
        content = infile.read()
    return content

# i tokens del file
def get_tokens (testo):
    
    sentences = nltk.tokenize.sent_tokenize(testo)
    all_tokens = []
    for sentence in sentences :
        token_sentence = nltk.tokenize.word_tokenize(sentence)
        all_tokens.extend(token_sentence)
        
    return all_tokens

# questa funzione annota le differenti parole del file
def annotate(tokens):
    
    tokens_pos = nltk.tag.pos_tag(tokens)
    
    print("\n")
    print("i 50 tokens nomi più frequenti nel testo sono \n")
    
    nome = []
    for token, pos in tokens_pos :
        if pos in  ['NN','NNP','NNS'] and len(token) > 1:  # se i pos fanno parte di ['NN','NNP','NNS'] e la lunghezza del token >1
            nome.append(token)                             # il token è un Nome e viene aggiunto nella lista nome
    tokens_comuni = FreqDist (nome)                        # la frequenza dei token nella lista nome
    token_pos_commini = tokens_comuni.most_common(50)      # top 50 degli elementi più frequenti
    for item, freq in token_pos_commini:
        print(f"{item} :\toccorrenze:  {freq}")
    print("\n")
        
    print("i 50 tokens aggettivi più frequenti nel testo sono \n")

    aggettivi = []
    for token, pos in tokens_pos :
        if pos in ['JJ', 'JJR'] and len(token) > 1:     # se i pos fanno parte di ['JJ', 'JJR'] e la lunghezza del token >1
            aggettivi.append(token)                     # il token è un aggettivo e viene aggiunto nella lista nome

    tokens_comuni = FreqDist (aggettivi)    
    token_pos_commini = tokens_comuni.most_common(50)   
    for item, freq in token_pos_commini:
        print(f"{item} :\toccorrenze:  {freq}")   
    print("\n")
       
    print("i 50 tokens verbi più frequenti nel testo sono \n")

    verbi = []
    for token, pos in tokens_pos :
        if pos in  ['VBG','VBP','VBN','VBD','VBZ'] and len(token) > 1:
            verbi.append(token)

    tokens_comuni = FreqDist (verbi)    
    token_pos_commini = tokens_comuni.most_common(50)   
    for item, freq in token_pos_commini:
        print(f"{item}: \toccorrenze:  {freq}")   
    print("\n")
       
    print("i 50 tokens avverbi più frequenti nel testo  sono \n")

    avverbi = []
    for token, pos in tokens_pos :
        if pos in ['RB'] and len(token) > 1:
            avverbi.append(token)
    tokens_comuni = FreqDist (avverbi)    
    token_pos_commini = tokens_comuni.most_common(50)   
    for item, freq in token_pos_commini:
        print(f"{item}: \toccorrenze:  {freq}")

#  la funzione   crea gli n-grammi della lunghezza specificata n dalla lista filtrata di elementi  
def get_freq_distr(list_of_elements, n):
    
    list_of_elements = [elem for elem in list_of_elements if len(elem) >= 2 and len(elem) not in ['.','(',')',':','"',';']]
    ngrammi = ngrams(list_of_elements, n)
    freq_distr = FreqDist(ngrammi)
    return freq_distr

# la funzione prende per input o parametro la lista restituita dalla funzione precedente e restituisce gli elementi del top-10 e le loro diverse frequenze       
def print_freq_distr(freq_distr, top_n = 10):
    
    for elem, freq in freq_distr.most_common(top_n): 
        print(f"{elem}: \toccorrenze: {freq}")
    print("\n")

# la funzione prende in input i token del corpus e restituisce il top-10 dei POS più frequenti nel corpus
def Token_pos(tokens):
    
    tokens_pos = nltk.tag.pos_tag(tokens)              # lista Token_Pos
    POS_list = []
    for token, pos in tokens_pos:
        if len(pos) > 1:
            POS_list.append(pos)
    token_comuni = FreqDist (POS_list)                 # frequenza dei pos  
    token_pos_commini = token_comuni.most_common(20)   # frequenza dei pos del top-20
    for item, freq in token_pos_commini:
        print(f"{item}: \toccorrenze:  {freq}")


# la funzione prende in input i token del testo e restituisce i bigrammi_pos del top-20      
def bigramm_pos(tokens):
    
    tokens_pos = nltk.tag.pos_tag(tokens)     # lista token_pos
    POS_list = []
    for tupla in tokens_pos:                  # per una tupla nella lista dei token_pos
        if len(tupla[0]) > 1:                 # se il primo elemento de la tupla cioè il token ha lunghezza > 1 viene il suo pos nella lista POS_list
            POS = tupla[1]
            POS_list.append(POS)
    list_pos = POS_list
    pos_bigram = nltk.bigrams(list_pos)       # della lista ottenuta mi faccio i bigrammi_POS
    freq_pos_bigram = FreqDist(pos_bigram)
    pos_bigram_top20 = freq_pos_bigram.most_common(20)   # dalla lista stampo il top-20 dei bigrammi_pos più frequenti
    for item, freq in pos_bigram_top20:
        print(f"{item}: \toccorrenze:  {freq}")


#la funzione prende in input i token del testo e restuisce i trigrammi_pos del top-20    come nella funzione precedente
def trigram_pos(tokens):
    
    tokens_pos = nltk.tag.pos_tag(tokens)
    POS_list = []
    for tupla in tokens_pos:
        if len(tupla[0]) > 1:
            POS = tupla[1]
            POS_list.append(POS)
    list_pos = POS_list
    pos_trigram = list(ngrams(list_pos, 3))
    freq_pos_trigram = FreqDist(pos_trigram)
    pos_trigram_top20 = freq_pos_trigram.most_common(20)
    for item, freq in pos_trigram_top20:
        print(f"{item}: \toccorrenze:  {freq}")

# la funzione prende in input i tokens del corpus e ci restituisce il top-10 dei tokens aggettivi + sostantivi più frequenti e la loro frequenza      
def top_10 (token):
    
    # Eseguo il POS tagging sulla lista di token
    pos_tags = nltk.pos_tag(token)
    
    # Creo bigrammi composti da un aggettivo e un sostantivo
    aggettivo_sostantivo_bigrammi = [(pos_tags[i][0], pos_tags[i + 1][0]) for i in range(len(pos_tags) - 1) if pos_tags[i][1].startswith('JJ') and pos_tags[i + 1][1].startswith('NN')]
    frequenza_bigrammi = Counter(aggettivo_sostantivo_bigrammi)      # Calcolo la frequenza dei bigrammi  
    top_10_bigrammi = frequenza_bigrammi.most_common(10)             # Ottengo i primi 10 bigrammi più frequenti
    for bigramma, frequenza in top_10_bigrammi:                      # Stampo i risultati
        print(f"Bigramma: {bigramma}, Frequenza: {frequenza}")

# la funzione prende in input i tokens del corpus e ci restituisce la lista del top-10 dei tokens aggettivi + sostantivi più frequenti       
def tokens_top10(token):
    
    pos_tags = nltk.pos_tag(token)
    list_pos1 = []
    # Creo bigrammi composti da un aggettivo e un sostantivo
    aggettivo_sostantivo_bigrammi = [(pos_tags[i][0], pos_tags[i + 1][0]) for i in range(len(pos_tags) - 1) if pos_tags[i][1].startswith('JJ') and pos_tags[i + 1][1].startswith('NN')]
    # Ottengo i primi 10 bigrammi o le 10 tuple più frequenti e metto nella lista
    for (token1, token2), count in nltk.FreqDist(aggettivo_sostantivo_bigrammi).most_common(10):
        list_pos1.append((token1, token2))
    
    return list_pos1

# la funzione ci restituisce la probabilità condizionata 
def prob_condizionata(bigram, all_tokens, corpus_size):
    
    bigrams = nltk.bigrams(all_tokens)                      # creo una lista di bigrammi da tutti i token
    bigram_freq = list(bigrams).count(bigram)               # Conta quante volte il bigramma compare nella lista di bigrammi
    first_token_freq = all_tokens.count(bigram[0])          # Conta quante volte il primo elemento del bigramma compare in tutti i token
    conditional_probability = bigram_freq / first_token_freq          # Calcola la probabilità condizionata
    return conditional_probability

# la funzione restituisce la probabilità del token singolo
def token_probability(token, all_tokens):
    
    token_freq = all_tokens.count(token)        # Conta quante volte il token compare nell'insieme di tutti i token
    probability = token_freq / len(all_tokens)  # Calcola la probabilità dividendo la frequenza del token per la lunghezza di tutti i token
    return probability                          # Restituisce la probabilità calcolata


# la funzione restituisce la probabilità congiunta 
def prob_congiunta(bigram, all_tokens):
    
    cond_prob = prob_condizionata(bigram, all_tokens, len(all_tokens))   # Calcola la probabilità condizionata del bigramma
    first_token_prob = token_probability(bigram[0], all_tokens)          # Calcola la probabilità del primo elemento del bigramma
    joint_probability = cond_prob * first_token_prob                     # Calcola la probabilità congiunta moltiplicando le due probabilità
    return joint_probability                                             # Restituisce la probabilità congiunta calcolata


# la funzione restituisce la mutual information
def MI(bigram, all_tokens):
    
    all_bigrams = list(nltk.bigrams(all_tokens))              # Crea una lista di tutti i bigrammi dai token forniti
    freq_bigram = all_bigrams.count(bigram)                   # Conta quante volte il bigramma specificato compare nella lista di tutti i bigrammi
    # Conta quante volte il primo e il secondo elemento del bigramma compaiono in tutti i tokens
    freq_token1 = all_tokens.count(bigram[0])
    freq_token2 = all_tokens.count(bigram[1])
    
    MI = math.log((freq_bigram * len(all_tokens)) / (freq_token1 * freq_token2), 2)   # Calcola la MI utilizzando la formula
    return MI                     # Restituisce il valore di MI calcolato


# la funzione calcola la local mutual information
def LMI(bigram, all_tokens):
    
    all_bigrams = list(nltk.bigrams(all_tokens))      # Crea una lista di tutti i bigrammi dai token forniti
    freq_bigram = all_bigrams.count(bigram)           # Conta quante volte il bigramma specificato compare nella lista di tutti i bigrammi
    Mi = MI(bigram, all_tokens)                       # Calcola l'informazione mutua utilizzando la funzione MI già definita
    LMi = freq_bigram * Mi                            # Calcola il Local Mutual Information moltiplicando la frequenza del bigramma per l'informazione mutua
    return LMi                                        # Restituisce il valore di Local Mutual Information calcolato


# la funzione calcola e restituisce la lista dei valori della MI
def top_10_mi (all_tokens):
    
    lista = []
    list_bigram_Top10 = tokens_top10(all_tokens)       # Ottiene la lista dei primi 10 bigrammi più frequenti
    for bigram in list_bigram_Top10:
        bigram_MI = MI(bigram, all_tokens)
        lista.append(bigram_MI)
        
    return lista                                       # Restituisce la lista dei valori della MI


# la funzione calcola e restituisce la lista dei valori della LMI        come nella funzione precedente
def top_10_Lmi (all_tokens):
    
    lista = []
    list_bigram_Top10 = tokens_top10(all_tokens)
    for bigram in list_bigram_Top10:
        bigram_LMI = LMI(bigram, all_tokens)
        lista.append(bigram_LMI)
        
    return lista


# la funzione ci stampa il numero di elementi comuni nelle due liste di MI e LMI  
def num_elem_comuni_top10 (listMI, listLMI):
    
    elementi_comuni = set(listMI) & set (listLMI)          # Calcola l'insieme degli elementi comuni tra le due liste
    numero_elementi_comuni = len(elementi_comuni)          # Calcola il numero di elementi comuni
    
    return numero_elementi_comuni


# la funzione restituisce la lista delle frasi che hanno una lunghezza tra 10 e 20 parole e che la metà dei token compaiono più di una volta nel corpus
def Trova_frasi_regolari(corpus):
    
    all_tokens = nltk.tokenize.word_tokenize(corpus)
    sentences = nltk.tokenize.sent_tokenize(corpus)
    
    # Seleziona le frasi candidate che hanno una lunghezza tra 10 e 20 parole
    candidate_sentences = [sentence for sentence in sentences if 10 <= len(tokenizza(sentence)) <= 20]
    # Seleziona le frasi che contengono almeno la metà dei token che compaiono più di una volta nel corpus
    selected_sentences = []
    for sentence in candidate_sentences:
        sentence_tokens =tokenizza(sentence)
        # token_counts = 0
        # for token in sentence_tokens:
        #     if all_tokens.count(token) >= 2:
        #         token_counts += 1
        token_counts = sum(1 for token in sentence_tokens if all_tokens.count(token) >= 2)
        if token_counts >= len(sentence_tokens) // 2:
            selected_sentences.append(sentence)

    return selected_sentences


# la funzione trova la frase con la massima frequenza media tra le frasi regolari
def get_AVG_MAX(Frasi_regolari, all_tokens):
    
    # Inizializzo le variabili per la massima frequenza media e la frase selezionata
    max_avg_frequency = 0
    selected_sentence = ""

    for sentence in Frasi_regolari:
        sentence_tokens = nltk.tokenize.word_tokenize(sentence)
        
        # Calcola la frequenza totale dei token nella frase
                                                                         # total_token_frequencies = 0
                                                                         # for token in sentence_tokens:
                                                                         # total_token_frequencies += all_tokens.count(token)
                                                                         
        total_token_frequencies = sum(all_tokens.count(token) for token in sentence_tokens)
        # Calcola la frequenza media
        avg_frequency = total_token_frequencies / len(sentence_tokens)

        # Aggiorna la frase selezionata se la frequenza media è maggiore della massima trovata finora
        if avg_frequency > max_avg_frequency:
            max_avg_frequency = avg_frequency
            selected_sentence = sentence
    
    print(selected_sentence, ": ", max_avg_frequency)

       
# la funzione trova la frase con la minima frequenza media tra le frasi regolari     come l funzione precedente
def get_AVG_MIN(Frasi_regolari, all_tokens):
    
    min_avg_frequency = float('inf')
    selected_sentence = ""
    
    for sentence in Frasi_regolari:
        sentence_tokens = nltk.tokenize.word_tokenize(sentence)
        
        total_token_frequencies = sum(all_tokens.count(token) for token in sentence_tokens)
        avg_frequency = total_token_frequencies / len(sentence_tokens)

        if avg_frequency < min_avg_frequency:
            min_avg_frequency = avg_frequency
            selected_sentence = sentence
            
    print(selected_sentence, ": ", min_avg_frequency)
   

# la funzione tokenizza un testo "stringa"
def tokenizza(testo):
    return nltk.word_tokenize(testo)
   

# la funzione calcola la probabilità condizionata del trigramma dato il bigramma
def probabilita_condizionata(trigramma, bigramma, tokens):
    bigrammi = list(nltk.bigrams(tokens))
    trigrammi = list(nltk.trigrams(tokens))
    # Calcola la probabilità condizionata del trigramma dato il bigramma
    prob_cond = trigrammi.count(trigramma) / bigrammi.count(bigramma)
    return prob_cond


def modello_markov(testo):
    
    tokens = tokenizza(testo)
    bigrammi = list(nltk.bigrams(tokens))  # Crea la lista di bigrammi del testo
    
    # Inizializzo la probabilità massima e la frase con la probabilità massima
    pmax = 0
    f_prob_max = ""
    
    # Trova frasi regolari nel testo
    frasi = Trova_frasi_regolari(testo)
    
    for frase in frasi:
        tokenf = tokenizza(frase)
        
        # Ottiene la lista di bigrammi e trigrammi dalla frase
        bigrammif = list(nltk.bigrams(tokenf))
        trigrammif = list(nltk.trigrams(tokenf))
        
        # Calcolo la probabilità del primo elemento della frase
        freq_elemento1 = tokens.count(tokenf[0])
        corpus_size = len(tokens)
        prob_1 = freq_elemento1 / corpus_size
        
        # Calcolo la probabilità del secondo elemento della frase dato il primo elemento
        prob_2 = bigrammi.count(bigrammif[0]) / tokens.count(bigrammif[0][0])
        # Inizializzo la probabilità della frase
        prob_frase = prob_1 * prob_2
        
        # Itero attraverso i trigrammi della frase
        k = 0
        for trigramma in trigrammif:
            # Calcola la probabilità condizionata del trigramma dato il bigramma corrispondente
            prob_congiunta = probabilita_condizionata(trigramma, bigrammif[k], tokens)
            # Moltiplico la probabilità della frase per la probabilità condizionata
            prob_frase *= prob_congiunta
            k += 1

            # Aggiorna la probabilità massima e la frase con la probabilità massima se necessario
            if prob_frase > pmax:
                pmax = prob_frase
                f_prob_max = frase
            
    return f_prob_max, (f" : {pmax:.4f}") 



# la funzione trova le entità nominate
def get_NE(test_tokens_pos):
    
    NE_tree = nltk.ne_chunk(test_tokens_pos)         # Crea un albero delle Named Entities 
    NE = []                                          # Inizializza una lista per memorizzare le Named Entities estratte
    for nodo in NE_tree:
        if hasattr(nodo, 'label'):
            entity_type = nodo.label() 
            entity = " ".join([token for token, POS in nodo.leaves()]) 
            NE.append((entity, entity_type))
    return NE


# la funzione ordina le entità nominate e stampa il top-15 delle entità più frequenti
def get_top_entities(NE_list, top_n=15):
    
    # inizializzo le liste 
    PERSON = []
    GPE = []
    GPS = []
    LOCATION = []
    ORGANISATION = []
    
    # scorro la lista delle entità nominate alla ricerca delle entity_type che rispettono e metto dentro alle liste
    for entity, entity_type in NE_list:
        if entity_type == "PERSON":
            PERSON.append(entity)
        elif entity_type == "GPE":
            GPE.append(entity)
        elif entity_type == "GPS":
            GPS.append(entity)
        elif entity_type == "LOCATION":
            LOCATION.append(entity)
        elif entity_type == "ORGANIZATION":
            ORGANISATION.append(entity)
    
    # La frequenza degli elementi dentro alle liste
    freq_persons = FreqDist(PERSON)
    freq_gpe = FreqDist(GPE)
    freq_gps = FreqDist(GPS)
    freq_locations = FreqDist(LOCATION)
    freq_organizations = FreqDist(ORGANISATION)
    
    # Gli elementi più frequenti
    top_persons = freq_persons.most_common(top_n)
    top_gpe = freq_gpe.most_common(top_n)
    top_gps = freq_gps.most_common(top_n)
    top_locations = freq_locations.most_common(top_n)
    top_organizations = freq_organizations.most_common(top_n)
    
    return {
        "PERSON": top_persons,
        "GPE": top_gpe,
        "GPS": top_gps,
        "LOCATION": top_locations,
        "ORGANISATION": top_organizations
    }
 


# funzione di analisi
def inizia(file):

    # lettura del file e tokenizzazione
    file_content = get_content(file) 
    file_tokens = get_tokens(file_content)
    list_bigram_Top10 = tokens_top10(file_tokens)
    file_tokens_pos = nltk.pos_tag(file_tokens)
    # letture per le NER
    NE_list = get_NE(file_tokens_pos)
    top_n = 15
    top_entities = get_top_entities(NE_list, top_n)
    
    # annotazione del testo e pos tagging
    annotate(file_tokens)
    # I top-20 n-grammi
    token_freq_dist = get_freq_distr(file_tokens, 1)
    bigrams_freq_dist = get_freq_distr(file_tokens, 2)
    trigrams_freq_dist = get_freq_distr(file_tokens, 3)
    quatrograms_freq_dist = get_freq_distr(file_tokens, 4)
    cinquegrams_freq_dist = get_freq_distr(file_tokens, 5)
    #
    print("\n")
    print("I 20 tokens più frequenti nel testo sono: \n")
    print_freq_distr(token_freq_dist, top_n = 20)
    #
    print(" I 20 bigrammi più frequenti nel testo sono: \n")
    print_freq_distr(bigrams_freq_dist, top_n = 20)
    #
    print(" I 20 trigrammi più frequenti nel testo sono: \n")
    print_freq_distr(trigrams_freq_dist, top_n = 20)
    #
    print(" I 20 quatrogrammi più frequenti nel testo sono: \n")
    print_freq_distr(quatrograms_freq_dist, top_n=20)
    #
    print(" I 20 cinquegrammi più frequenti nel testo sono: \n")
    print_freq_distr(cinquegrams_freq_dist, top_n = 20)
    #
    print("\n")
    print("il top 20 dei token pos più frequenti \n")
    Token_pos(file_tokens)
    #
    print("\n")
    print("il top 20 dei bigrammi pos più frequenti \n")
    bigramm_pos(file_tokens)
    #
    print("\n")
    print("il top 20 dei trigrammi pos più frequenti \n")
    trigram_pos(file_tokens)
    print("\n")
    #
    print("I top-10 bigrammi composti da Aggetivo e Sostantivo \n")
    top_10(file_tokens)
    print("\n")
    #
    print("La probabilità condizionata massima, e relativo valore di probabilità è:\n")
    max_freq = 0
    for elem1 in list_bigram_Top10:
        bigram = elem1
        print(bigram)
        prob = prob_condizionata(bigram, file_tokens, len(file_tokens)) 
        if prob > max_freq:
            max_freq = prob
            print("Probabilità condizionata:", max_freq)
            break
    print("\n")
    #
    print("La probabilità congiunta massima, e relativo valore di probabilità è:\n")
    max_freq = 0
    for bigram in list_bigram_Top10:
        print(bigram)
        bigram_joint_prob = prob_congiunta(bigram, file_tokens)
        if(bigram_joint_prob > max_freq):
            max_freq = bigram_joint_prob
            print("probabilità congiunta : ", max_freq)
            break
    print("\n")
    #
    print(" MI (Mutual Information) massima, e relativo valore di MI\n")
    max_freq = 0
    for bigram in list_bigram_Top10:
        print(bigram)
        bigram_MI = MI(bigram, file_tokens)
        if(bigram_MI > max_freq):
            max_freq = bigram_MI
            print( "MI è :\t", max_freq)
            break
    print("\n")
    #
    print(" LMI (Local Mutual Information) massima, e relativo valore di LMI\n")
    max_freq = 0
    for bigram in list_bigram_Top10:
        print(bigram)
        bigram_LMI = LMI(bigram, file_tokens)
        if(bigram_LMI > max_freq):
            max_freq = bigram_LMI
            print( "La LMI è :\t", max_freq)
            break
    print("\n")
    #
    # lista dei valori della mutual information
    MI_list_10 = top_10_mi(file_tokens)
    #
    # lista dei valori della local mutual information
    LMI_list_10 = top_10_Lmi(file_tokens)
    #
    print(" il numero di elementi MI e LMI in  comune sono :\n")
    elementi_comuni = num_elem_comuni_top10(MI_list_10, LMI_list_10)
    if elementi_comuni == 0:
        print(f"non ci sono elementi in comune")
    else:
        print(elementi_comuni)
    #
    # La lista delle frasi regolari per l'analisi 
    frasi_rego = Trova_frasi_regolari(file_content)
    print("\n")
    #
    print(" La frase con la media della distribuzione di frequenza dei token più alta è: \n")
    get_AVG_MAX(frasi_rego, file_tokens)
    print("\n")
    #
    print(" La frase con la media della distribuzione di frequenza dei token più bassa è: \n")
    get_AVG_MIN(frasi_rego, file_tokens)
    print("\n")
    #
    markov2 = modello_markov(file_content)
    print("La frase con probabilità più alta secondo il modello di Markov di ordine 2 è: \n")
    print(markov2)
    print("\n")
    #
    print("Entità Nominate \n")
    for entity_type, entities in top_entities.items():
        print(f"                   \tTop {top_n} entities for {entity_type}:\n")
        for entity, frequency in entities:
            print(f"{entity}: {frequency} occurrences")
    print("\n")
    
    
# funzione principale    
def main(file):
    
    print(f"il risultato dell'analisi del file {file}.\n")
    inizia(file)
    print("\n")
    print("Fine")
if __name__ == "__main__":
    main(sys.argv[1]) 


    