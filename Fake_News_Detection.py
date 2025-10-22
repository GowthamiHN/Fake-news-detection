#!/usr/bin/env python
# coding: utf-8

# # Importing the libraries

# In[1]:


import numpy as np
import pandas as pd
import nltk
from wordcloud import WordCloud
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import seaborn as sns


# # Loading the dataset

# In[2]:


True_news=pd.read_csv(r'TrueNews.csv')
Fake_news=pd.read_csv(r'FakeNews.csv')


# In[3]:


#add the column 'Label'
True_news['label']=0
Fake_news['label']=1


# In[4]:


#number of rows and columns
print(True_news.shape)
print(Fake_news.shape)


# In[5]:


#first 5 rows
True_news.head()


# In[6]:


#first 5 rows
Fake_news.head()


# In[7]:


#extracting only the 'text' and 'label' column
dataset1=True_news[['text','label']]
dataset2=Fake_news[['text','label']]
#combining into a single dataset
dataset=pd.concat([dataset1,dataset2])


# In[8]:


#number of rowsw and columns
dataset.shape


# In[9]:


dataset.head()


# In[10]:


#balanced or unbalanced dataset
dataset['label'].value_counts()


# In[11]:


#checking for missing values
dataset.isnull().sum()


# In[12]:


#shuffle the dataset
dataset = dataset.sample(frac=1)
dataset.head(10)


# # Data Pre-Processing

# In[13]:


from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# In[14]:


ps=WordNetLemmatizer()
stopwords=stopwords.words('english')


# In[15]:


def cleaning_data(row):
    #convert text to into lower case
    row=row.lower()
    
    #take only words from text and remove number and special character using Regx
    row=re.sub('[^a-zA-Z]',' ',row)
    
    #split the data and make token.
    token=row.split()
    
    #lemmatise the word and remove stop words like a,an,the,is,are....
    news = [ps.lemmatize(word) for word in token if not word in stopwords]
    
    #finally join all the token with space
    cleaned_news=' '.join(news)
    
    #retrun cleaned data
    return cleaned_news


# In[ ]:


dataset['text']=dataset['text'].apply(lambda x :cleaning_data(x))


# # Data Visualisation

# In[ ]:


#real news
df1 = dataset[dataset["label"] == 0]
#fakenews
df2 = dataset[dataset["label"] == 1]
print(len(df1))
print(len(df2))


# In[ ]:


#function to generate word cloud
def WordCloudFun(data):
    wordcloud = WordCloud(background_color="black",width=1000,height=800).generate(' '.join(data.tolist()))
    plt.figure(figsize=(20,10),facecolor='k')
    plt.axis("off")
    plt.lmshow(wordcloud)


# In[ ]:


rn=df1['text']
fn=df2['text']


# In[ ]:


#function to plot ngrams
def TopNgrams(corpus,title,ylabel,xlabel="number of Occurances",n=2):
    true_b=(pd.Series(nltk.ngrams(' '.join(corpus).split(),n)).value_counts())[:20]
    true_b.sort_values().plot.barh(color='#b31e72',width= .9,figsize=(12 ,8))
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    plt.show()


# In[ ]:


TopNgrams(rn,'Top 20 Frequently Ocuuring Real news', "Bigrams",n=2)


# In[ ]:


TopNgrams(fn,'Top 20 Frequently Occuring fake news',"Bigram",n=2)


# # Splitting the data

# In[ ]:


#separating the 'text' and 'label' columns
x=dataset.iloc[:35000,0]
y=dataset.iloc[:35000,1]
x.shape,y.shape


# In[ ]:


x.head()


# In[ ]:


y.head()


# In[ ]:


#splitting the data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size = 0.2,random_state = 0)


# In[ ]:


x_train.shape,y_train.shape


# In[ ]:


x_test.shape,y_test.shape


# # Vectorizing the data

# In[ ]:


#TfidfVectorizer
vectorizer = TfidfVectorizer(max_features = 500 , lowercase=False , ngram_range=(1,2))


# In[ ]:


#vectorizing training data
x_train=vectorizer.fit_transform(x_train).toarray()
x_train=pd.DataFrame(x_train,columns=vectorizer.get_feature_names_out())
print(x_train.shape)


# In[ ]:


#vectorizing testing data
x_test=vectorizer.transform(x_test).toarray()
x_test=pd.DataFrame(x_test,columns=vectorizer.get_feature_names_out())
print(x_test.shape)


# In[ ]:


#check balanced data or not
y_train.value_counts()


# In[ ]:


y_test.value_counts()


# # Linear SVM

# In[ ]:


#training the model
clf = LinearSVC(random_state=0,tol=1e-5)
clf.fit(x_train,y_train)


# In[ ]:


#predictions for test data
y_pred=clf.predict(x_test)


# # Evaluating the model

# In[ ]:


#accuracy score
print(accuracy_score(y_test,y_pred))


# In[ ]:


print(confusion_matrix(y_test,y_pred))


# In[ ]:


print(classification_report(y_test,y_pred))


# # Detection Function

# In[ ]:


def FakeNewsDetector(news):
    news=cleaning_data(str(news))
    res=clf.predict(vectorizer.transform([news]).toarray())
    if res==0:
        print("Real news")
    else:
        print("Fake news")


# In[ ]:


FakeNewsDetector("Trump wants Postal Service to charge 'much more' for Amazon shipments")

