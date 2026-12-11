# customer_segmentation-app
Streamlit app that segments customers by annual income and spending behaviour using K-Means clustering. Includes cluster visualization, named segments, elbow and silhouette analysis, new customer prediction and CSV download. Built with Python, pandas, scikit-learn and matplotlib.
Customer Segmentation Dashboard

This is a machine learning web app built with Python and Streamlit. It groups customers based on their annual income and purchasing behaviour (spending score) using K-Means clustering, an unsupervised machine learning algorithm. The goal is to help a business understand its customer types and target each group better.

Features

• Preview of the dataset and the number of customers in each segment
• Scatter plot of the clusters with centroids
• Automatically named segments, such as "High income, high spending"
• Summary table of average income and spending for each segment
• Elbow and silhouette analysis to help choose the best number of clusters
• Prediction of the segment for a new customer
• Option to download the segmented data as a CSV file
• Slider to choose the number of clusters

Technologies used

Python, Streamlit, pandas, scikit-learn and matplotlib.
