"""Case Study Lab: multipage hub for the Projects at Scaler case studies."""
import streamlit as st

from views import ads, co2, countries, home, ipl, shorts, summary

st.set_page_config(page_title="Case Study Lab", page_icon=":material/science:", layout="wide")

pages = {
    "Overview": [st.Page(home.render, title="Case Study Lab", url_path="home", default=True,
                         icon=":material/home:")],
    "Interactive case studies": [
        st.Page(co2.render, title="CO2 Emissions", url_path="co2", icon=":material/directions_car:"),
        st.Page(shorts.render, title="YouTube Shorts", url_path="shorts", icon=":material/smart_display:"),
        st.Page(ads.render, title="Ad Targeting", url_path="ad-targeting", icon=":material/ads_click:"),
        st.Page(countries.render, title="Country Segments", url_path="countries", icon=":material/public:"),
        st.Page(ipl.render, title="IPL Analytics", url_path="ipl", icon=":material/sports_cricket:"),
    ],
    "Notebook summaries": [
        st.Page(summary.make("adclick"), title="Ad Click Prediction", url_path="ad-click", icon=":material/description:"),
        st.Page(summary.make("amazon"), title="Amazon Recommender", url_path="amazon", icon=":material/description:"),
        st.Page(summary.make("rag"), title="RAG Pipeline", url_path="rag", icon=":material/description:"),
        st.Page(summary.make("plates"), title="License Plate Blurring", url_path="plates", icon=":material/description:"),
        st.Page(summary.make("sales"), title="Text Mining", url_path="text-mining", icon=":material/description:"),
    ],
}
st.navigation(pages).run()
