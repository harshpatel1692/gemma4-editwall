#!/usr/bin/env bash
# launch.sh JOB INSTANCE_TYPE [AZ] [MAX_HOURS] [DISK_GB] - one-time SPOT instance (never on-demand), terminate on stop.
set -euo pipefail
. "$(dirname "$0")/env.sh"; guard_account
JOB=$1; ITYPE=$2; AZ=${3:-us-east-2a}; MAXH=${4:-10}; DISK=${5:-400}
if [ "${GPU:-0}" = 1 ]; then
  AMI=$(aws ec2 describe-images --owners amazon --filters 'Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*' --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
fi
AMI=${AMI:-$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query Parameter.Value --output text)}
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$SG_NAME Name=vpc-id,Values=$VPC --query 'SecurityGroups[0].GroupId' --output text)
SUBNET=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC Name=availability-zone,Values=$AZ --query 'Subnets[0].SubnetId' --output text)
UD=$(sed "s/__BUCKET__/$BUCKET/; s/__JOB__/$JOB/; s/__MAXH__/$MAXH/" "$(dirname "$0")/bootstrap.sh" | base64 -w0)
aws ec2 run-instances --image-id "$AMI" --instance-type "$ITYPE" --key-name "$KEY" --security-group-ids "$SG" \
  --subnet-id "$SUBNET" --iam-instance-profile Name=$ROLE --user-data "$UD" \
  --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK,VolumeType=gp3,DeleteOnTermination=true}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=g4-paper-$JOB},{Key=project,Value=g4-paper}]" \
  --query 'Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]' --output text
