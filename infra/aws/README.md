# Deploying DriveSense to AWS

This is how I deployed it, from Git Bash on Windows with Docker running. It needs the AWS CLI and an IAM user
with an access key (`aws configure`, region `eu-north-1`). While the stack runs it costs about $0.05 an hour,
so delete it when you're done.

Run these from the repo root.

1. Build the Lambda image and push it to ECR:
   ```bash
   ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
   REPO=$ACCOUNT.dkr.ecr.eu-north-1.amazonaws.com/drivesense-ingest
   aws ecr create-repository --repository-name drivesense-ingest
   aws ecr get-login-password | docker login --username AWS --password-stdin ${REPO%%/*}
   docker build -f infra/lambda_ingest/Dockerfile -t $REPO:v1 .
   docker push $REPO:v1
   ```
2. Create the stack. The password must be at least 16 letters and digits, and only your own IP can reach the
   server's ports:
   ```bash
   aws cloudformation create-stack --stack-name drivesense --template-body file://infra/aws/stack.yaml \
     --capabilities CAPABILITY_NAMED_IAM --parameters \
     ParameterKey=IngestImageUri,ParameterValue=$REPO:v1 \
     ParameterKey=DbPassword,ParameterValue=$(openssl rand -hex 16) \
     ParameterKey=MyIp,ParameterValue=$(curl -s https://checkip.amazonaws.com)/32
   aws cloudformation wait stack-create-complete --stack-name drivesense      # about 15 minutes
   aws cloudformation describe-stacks --stack-name drivesense --query "Stacks[0].Outputs" --output table
   ```
   The EC2 instance clones this repo and starts the containers by itself. Give it about 5 more minutes after
   the stack is done, then `ApiUrl` from the outputs opens the API docs.
3. Upload the trips. Every file starts the ingest Lambda:
   ```bash
   python -m sim.generate_drivers
   python infra/aws/split_trips.py
   aws s3 sync sim/data/upload s3://drivesense-trips-$ACCOUNT/
   ```
4. Measure, with the IP from `AppPublicIp`:
   ```bash
   python -m eval.latency_eval --name aws-eu-north-1 --memory-agent http://<AppPublicIp>:8101 --mcp http://<AppPublicIp>:8103/mcp
   ```
5. Delete everything. The bucket has to be empty first, and the stack deletion takes 20-40 minutes because of
   the database and the Lambda's network interfaces:
   ```bash
   aws s3 rm s3://drivesense-trips-$ACCOUNT --recursive
   aws cloudformation delete-stack --stack-name drivesense
   aws cloudformation wait stack-delete-complete --stack-name drivesense
   aws ecr delete-repository --repository-name drivesense-ingest --force
   ```
   The database is deleted without a final snapshot, and the logs go with the stack, so nothing is left that
   costs money. Delete the IAM user's access key at the end.
