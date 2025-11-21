import pandas as pd
import re

# Load 
def load(data_path):
    data = []
    with open(data_path, 'r', encoding='latin-1') as data_file:
        for record in data_file:
            record = record.strip()
            if record:  
                # Split on the last comma to separate the message from the label
                message, label = record.rsplit(',', 1)
                data.append([message, label])
    
    return pd.DataFrame(data, columns=["text", "label"])

# Feature extraction
def extract_features(data):
    features = pd.DataFrame()
    
    # 1. Number of Characters in Message
    features['num_characters'] = data['text'].apply(len)
    
    # 2. Number of Currency Symbols
    currency_symbols = ['$', '£', '€']
    features['num_currency_symbols'] = data['text'].apply(
        lambda c: sum(1 for symbol in c if symbol in currency_symbols)
    )
    
    # 3. Number of Numeric Strings
    features['num_numeric_strings'] = data['text'].apply(
    lambda x: len(re.findall(r'\+?\d{3,}', x))  
    )
    
    # 4. Frequency of most popular words
    frequent_words = ['free', 'win', 'won', 'discount', 'offer', 'complimentary', 'prize', 'freephone', 'winner', 'award', 'awarded', 'urgent']
    features['num_popular_word_count'] = data['text'].apply(
        lambda p: sum(p.lower().split().count(word) for word in frequent_words)
    )
    
    # 5. Count of email addresses and URLs
    features['num_emails_and_urls'] = data['text'].apply(
        lambda x: len(re.findall(r'[A-Z0-9a-z._%+-]+@[A-Z0-9a-z.-]+\.[A-Za-z]{2,}', x)) +
                      len(re.findall(r'https?://[^\s]+|www\.[^\s]+', x))
    )
    
    # 6. Count of special characters
    special_characters = r'@#$%^&*()_+[]{}|;:\'",<>/~`'
    features['num_special_characters'] = data['text'].apply(
    lambda x: sum(x.count(char) for char in special_characters)
    )
    
    # Combine features with labels
    features['label'] = data['label'] 
    
    return features

#Create the ARFF file    
def save_to_arff_file(df, arff_loc):
    with open(arff_loc, 'w', encoding='utf-8') as data_file:
        data_file.write("@RELATION sms_spam\n\n")
        data_file.write("@ATTRIBUTE num_characters NUMERIC\n")
        data_file.write("@ATTRIBUTE num_currency_symbols NUMERIC\n")
        data_file.write("@ATTRIBUTE num_numeric_strings NUMERIC\n")
        data_file.write("@ATTRIBUTE num_popular_word_count NUMERIC\n")
        data_file.write("@ATTRIBUTE num_emails_and_urls NUMERIC\n")
        data_file.write("@ATTRIBUTE num_special_characters NUMERIC\n")
        data_file.write("@ATTRIBUTE class {ham, spam}\n\n")
        data_file.write("@DATA\n")
        for i, rows in df.iterrows(): 
            data_file.write(f"{rows['num_characters']},{rows['num_currency_symbols']},{rows['num_numeric_strings']},")
            data_file.write(f"{rows['num_popular_word_count']},{rows['num_emails_and_urls']},{rows['num_special_characters']},{rows['label']}\n")

if __name__ == "__main__":
    file_path = 'english_big.txt'  
    data = load(file_path)
    feature_set = extract_features(data)
    save_to_arff_file(feature_set, 'spam.arff')
