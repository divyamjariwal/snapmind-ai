import streamlit as st

from frontend.home import HomePage


def main():

    home = HomePage()
    home.run()


if __name__ == "__main__":
    main()