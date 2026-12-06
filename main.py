import json

FILE_NAME = "library.json"

def load_books():
    try:
        with open(FILE_NAME, "r") as file:
            return json.load(file)
    except FileNotFoundError:
        return []

def save_books(books):
    with open(FILE_NAME, "w") as file:
        json.dump(books, file, indent=4)

def add_book(title, author):
    books = load_books()
    books.append({"title": title, "author": author})
    save_books(books)
    print("Book added successfully!")

def view_books():
    books = load_books()
    for book in books:
        print(book["title"], "-", book["author"])

if __name__ == "__main__":
    add_book("Python Basics", "John")
    view_books()

def search_book(title):
    books = load_books()
    for book in books:
        if book["title"].lower() == title.lower():
            print("Book found:", book)
            return
    print("Book not found!")

def delete_book(title):
    books = load_books()
    for book in books:
        if book["title"].lower() == title.lower():
            books.remove(book)
            save_books(books)
            print("Book deleted successfully!")
            return
    print("Book not found!")

def update_book(old_title, new_title, new_author):
    books = load_books()
    for book in books:
        if book["title"].lower() == old_title.lower():
            book["title"] = new_title
            book["author"] = new_author
            save_books(books)
            print("Book updated successfully!")
            return
    print("Book not found!")