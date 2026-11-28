import nltk
from nltk.chat.util import Chat, reflections

# Changed reflection data
reflections = {
    "i am": "you are",
    "i was": "you were",
    "i": "you",
    "i'm": "you are",
    "i'd": "you would",
    "i've": "you have",
    "i'll": "you will",
    "my": "your",
    "you are": "I am",
    "you were": "I was",
    "you've": "I have",
    "you'll": "I will",
    "your": "my",
    "yours": "mine",
    "you": "me",
    "me": "you"
}

# Changed chatbot conversation data
pairs = [

    [
        r"my name is (.*)",
        ["Hello %1! Nice to meet you. How can I help you today?"]
    ],

    [
        r"hi|hey|hello",
        ["Hello!", "Hey there!", "Hi! Welcome to StudyBot."]
    ],

    [
        r"what is your name ?",
        ["I am StudyBot, your personal learning assistant."]
    ],

    [
        r"how are you ?",
        ["I am doing great! How about you?"]
    ],

    [
        r"sorry (.*)",
        ["No problem!", "That's completely alright."]
    ],

    [
        r"i am fine",
        ["That's great! What would you like to learn today?"]
    ],

    [
        r"i'm (.*) doing good",
        ["Glad to hear that!", "That's wonderful!"]
    ],

    [
        r"(.*) age?",
        ["I am a computer program, so I don't have an age."]
    ],

    [
        r"what (.*) want ?",
        ["I want to help students learn and improve their skills."]
    ],

    [
        r"(.*) created ?",
        ["I was created using Python and the NLTK library."]
    ],

    [
        r"(.*) (location|city) ?",
        ["I live in the digital world!"]
    ],

    [
        r"how is weather in (.*)?",
        [
            "I cannot check live weather, but I hope the weather in %1 is pleasant!",
            "I hope you are enjoying the weather in %1."
        ]
    ],

    [
        r"i work in (.*)?",
        ["That's interesting! Tell me more about your work at %1."]
    ],

    [
        r"(.*)raining in (.*)",
        [
            "I hope you are staying safe from the rain in %2.",
            "Rainy days are perfect for learning something new!"
        ]
    ],

    [
        r"how (.*) health(.*)",
        ["I am a computer program, so I don't have physical health."]
    ],

    [
        r"(.*) (sports|game) ?",
        ["I enjoy discussing football, cricket, and other sports."]
    ],

    [
        r"who (.*) sportsperson ?",
        [
            "Virat Kohli",
            "Cristiano Ronaldo",
            "Lionel Messi",
            "M. S. Dhoni"
        ]
    ],

    [
        r"who (.*) (moviestar|actor)?",
        ["My favorite actor is Robert Downey Jr."]
    ],

    [
        r"(.*) programming(.*)",
        ["Programming is fun! You can start with Python or JavaScript."]
    ],

    [
        r"(.*) python(.*)",
        ["Python is a beginner-friendly programming language."]
    ],

    [
        r"(.*) data science(.*)",
        [
            "Data science involves collecting, analyzing, and interpreting data."
        ]
    ],

    [
        r"(.*) course(.*)",
        [
            "You can explore online courses on Python, web development, and data science."
        ]
    ],

    [
        r"(.*) help(.*)",
        [
            "Sure! I can help you with programming, studies, and general questions."
        ]
    ],

    [
        r"quit",
        [
            "Goodbye! Keep learning and keep growing.",
            "It was nice talking to you. See you soon!"
        ]
    ]

]


# Function to start the chatbot
def start_chatbot():

    print("Hello! I am StudyBot, your learning assistant.")
    print("Type 'quit' to end the conversation.")

    chatbot = Chat(pairs, reflections)

    chatbot.converse()


# Start the conversation
if __name__ == "__main__":
    start_chatbot()
