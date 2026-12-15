# Customer Risk
This project determines the credit risk for bank applications given a customer's information. 

The top project features include: sklearn pipelines, and synthetic data drift, and automatic model training. 

## FastAPI, Docker, AWS ECS
FastAPI is used to interact with the pipeline. 

Docker Hub has image: mgit00/customer-risk-application:latest

AWS ECS URL: http://3.15.204.160:8000/docs

Deployed on AWS ECS: note that :8000 should be added to link since uvicorn specifies port 8000. 
