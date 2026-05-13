import streamlit as st
from PIL import Image
from utils.navigation import hide_default_sidebar, render_sidebar

st.set_page_config(page_title="Home - CourseCompass", page_icon="🏠", layout="wide")

hide_default_sidebar()

render_sidebar()

def home_page():
	try:
		logo = Image.open('assets/images/logo/logo.png')
		col1, col2 = st.columns([1, 5])
		with col1:
			st.image(logo, width=72)
		with col2:
			st.markdown('<div style="font-size: 2rem; font-weight: 700; color: #0ea5e9;">CourseCompass</div>', unsafe_allow_html=True)
	except Exception:
		st.markdown("# CourseCompass")

	st.markdown("## Find the right courses, faster")
	st.markdown("---")

	st.markdown("### Problem")
	st.markdown("- Learners struggle to find courses that match their goals and skill level at scale.")

	st.markdown("### Solution")
	st.markdown("- Personalized recommendations using hybrid models to increase relevance and completion.")

	st.markdown("### Technology")
	st.markdown("- Collaborative filtering, content-based embeddings, and a lightweight hybrid ensemble.")

	st.markdown("---")

	st.markdown("If you want, go to **Insights** to explore data trends or **Recommendations** to view sample suggestions.")

home_page()
