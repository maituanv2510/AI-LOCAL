def process_text(text):
    # Remove leading and trailing spaces
    text = text.strip()
    
    # Replace multiple spaces with a single space
    text = ' '.join(text.split())
    
    # Convert the text to sentence case
    text = text.capitalize()
    
    return text

# Demonstrate the function using the sample input
sample_input = input("Enter a string: ")
result = process_text(sample_input)
print(result)