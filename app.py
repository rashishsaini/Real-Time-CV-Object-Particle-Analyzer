"""Streamlit entry point for the image-based MVP."""

import streamlit as st


def main():
    """Render the initial analyzer interface."""
    st.title("Image-Based Particle Analyzer")
    st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    st.info("Image analysis is not implemented yet.")


if __name__ == "__main__":
    main()
