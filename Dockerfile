FROM r8.im/cog-base:cuda11.8-python3.10-torch2.0.0

# Copy requirements first for better caching
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Now copy the rest of the code
COPY . /src

# Set working directory
WORKDIR /src
