# Copy to env.sh and fill in your own account. Spot instances only.
export AWS_PROFILE=<profile> AWS_REGION=${REGION:-us-east-2} AWS_DEFAULT_REGION=${REGION:-us-east-2}
ACCOUNT=<aws-account-id>
BUCKET=<your-private-bucket>
ROLE=<instance-profile-with-s3-access>
KEY=<ec2-key-pair>
SG_NAME=<security-group-name>
guard_account() { :; }
