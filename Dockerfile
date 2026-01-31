FROM public.ecr.aws/lambda/python:3.10

# Install system dependencies for OpenCV
RUN yum install -y mesa-libGL

# Copy and install requirements
COPY requirements.txt .
# --prefer-binary prevents pip from trying to compile h5py from source
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

# Copy your model and handler code
# Ensure the model filename matches exactly what is in your local folder
COPY app.py ${LAMBDA_TASK_ROOT}
COPY plant_whisperer_final.keras ${LAMBDA_TASK_ROOT}

CMD [ "app.lambda_handler" ]