import os
import yaml
import torch
import torch.distributed as dist

def load_config(config_path):
    """加载yaml配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def setup_ddp(rank, world_size, master_port):
    """初始化分布式训练环境"""
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(master_port)
    os.environ['NCCL_DEBUG'] = 'INFO'
    os.environ['NCCL_SOCKET_IFNAME'] = 'eth0'
    os.environ['NCCL_IB_DISABLE'] = '1'
    
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend='nccl',
        init_method=f'tcp://127.0.0.1:{master_port}',
        world_size=world_size,
        rank=rank
    )

def create_dirs(config):
    """创建所需目录"""
    dirs = [
        config['train_weights_save_dir'],
        config['visual_save_dir'],
        config['log_dir']
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def unzip_camo(zip_path, unzip_path):
    """解压CAMO数据集"""
    import zipfile
    if not os.path.exists(unzip_path):
        print(f"解压CAMO数据集到 {unzip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(unzip_path)
        print("解压完成！")
    else:
        print("CAMO数据集已解压，跳过")