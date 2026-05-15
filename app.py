import os
import shutil
import torch
from flask import Flask, request, render_template, redirect, url_for, jsonify
from PIL import Image
import requests
from torchvision import transforms
from zhipuai import ZhipuAI

# 创建Flask应用实例
app = Flask(__name__)

# 图像分类相关常量定义
# 定义可能的图像分类标签
LABELS = ['benign','malignant', 'normal']
# 数据集所在目录路径
DATA_DIR = 'E:/modelTrain/Dataset_BUSI_with_GT/'
# 训练好的模型保存路径
MODEL_PATH = 'E:/modelTrain/Resnet_fineTuning.pth'

# 新增：三个文件夹路径常量，分别用于存放不同分类的图像
BENIGN_DIR = 'E:/modelTrain/Dataset_BUSI_with_GT/benign/'
MALIGNANT_DIR = 'E:/modelTrain/Dataset_BUSI_with_GT/malignant/'
NORMAL_DIR = 'E:/modelTrain/Dataset_BUSI_with_GT/normal/'

# 新增：保存掩码图片的文件夹路径常量（假设在static/uploads下创建mask_images子文件夹）
MASK_IMAGE_UPLOAD_DIR = os.path.join(app.root_path,'static', 'uploads','mask_images')

# 定义数据增强变换函数
def define_data_transforms():
    """
    这个函数定义了对输入图像进行的数据增强和预处理操作。

    返回值：
    - 一个由多个变换操作组合而成的对象，用于对图像依次进行以下操作：
        1. 将图像的大小调整为256x256像素。
        2. 从调整后的图像中心裁剪出224x224像素的区域。
        3. 将图像转换为张量形式，以便于在深度学习模型中进行处理。
        4. 对图像的每个通道进行标准化处理，使其均值和标准差符合特定的值，有助于模型的训练和性能提升。
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

# 图像分类模型预测函数
def predict_image(model, image_path):
    """
    使用给定的模型对指定路径的图像进行分类预测。

    参数：
    - model：已经加载好的深度学习模型，用于对图像进行分类。
    - image_path：待预测图像的文件路径。

    返回值：
    - 根据模型预测结果返回对应的分类标签，标签从LABELS列表中选取。
    """
    # 根据是否有可用的GPU来选择设备，若有则使用GPU，否则使用CPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    transform = define_data_transforms()
    model.eval()
    with torch.no_grad():
        # 打开指定路径的图像
        img = Image.open(image_path)
        # 对图像进行预处理变换，并增加一个维度（用于批量处理，这里批量大小为1），然后将其移动到选定的设备上
        inputs = transform(img).unsqueeze(0).to(device)
        # 使用模型进行预测，得到输出结果
        outputs = model(inputs)
        # 从输出结果中选取概率最大的类别索引
        _, preds = torch.max(outputs, 1)
        # 根据索引从LABELS列表中获取对应的分类结果
        result = LABELS[preds.item()]
    return result

# 智谱AI相关配置
ZHIPUAI_API_KEY = "48a11154f23c9abf6f0aaf40bfef549e.saB5aqsTpouWXwBb"  # 替换为你的真实API密钥
client = ZhipuAI(api_key=ZHIPUAI_API_KEY)

# 存储对话历史的变量，用于记录用户与医疗助手之间的交互内容
conversation_history = ""
# 存储图像相关操作结果的变量，如图片分类结果、图片链接等
image_result = ""

# 发送请求到智谱AI API并获取回答的函数
def get_zhipuai_response(user_message):
    response = client.chat.completions.create(
        model="glm-4v",  # 假设的模型名称，根据实际情况替换
        messages=[
            {
                "role": "system",
                "content": "你是一个乐于解答各种问题的助手，你的任务是为用户提供专业、准确、有见地的建议。"
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        top_p=0.7,
        temperature=0.95,
        max_tokens=1024,
        tools=[{"type": "web_search", "web_search": {"search_result": True}}],
        stream=True
    )
    full_response = ""
    for trunk in response:
        if hasattr(trunk, 'text'):
            full_response += trunk.text
        elif hasattr(trunk, 'choices') and len(trunk.choices) > 0:
            if hasattr(trunk.choices[0], 'delta') and hasattr(trunk.choices[0].delta, 'content'):
                full_response += trunk.choices[0].delta.content
            elif hasattr(trunk.choices[0], 'text'):
                full_response += trunk.choices[0].text
        elif hasattr(trunk, 'content'):
            full_response += trunk.content
    return full_response

@app.route('/', methods=['GET', 'POST'])
def index():
    global conversation_history
    global image_result
    error_message = ""

    if request.method == 'POST':
        if 'image' in request.files:
            file = request.files['image']
            if file.filename!= '':
                # 确定上传文件保存的目录路径，在应用的static/uploads文件夹下
                upload_dir = os.path.join(app.root_path,'static', 'uploads')
                # 如果目录不存在则创建它，exist_ok=True表示如果目录已存在则不报错
                os.makedirs(upload_dir, exist_ok=True)
                file_path = os.path.join(upload_dir, file.filename)
                file.save(file_path)

                model = torch.load(MODEL_PATH)
                result = predict_image(model, file_path)

                # 生成上传图片在Flask应用中可访问的静态文件路径
                image_url = url_for('static', filename='uploads/' + file.filename)
                upload_status = True

                # 查找对应的掩码图片
                mask_image_path = None
                if result == 'benign':
                    mask_image_path = find_mask_image(BENIGN_DIR, file.filename)
                elif result =='malignant':
                    mask_image_path = find_mask_image(MALIGNANT_DIR, file.filename)
                elif result == 'normal':
                    mask_image_path = find_mask_image(NORMAL_DIR, file.filename)

                if mask_image_path:
                    # 获取掩码图片相对于应用静态文件夹的相对路径
                    relative_mask_image_path = os.path.relpath(mask_image_path, os.path.join(app.root_path,'static'))
                    mask_image_url = '/static/' + relative_mask_image_path.replace('\\', '/')
                    print("生成的分割图片链接:", mask_image_url)
                    image_result += f"用户: 上传图片并分类\n医疗助手: 图片分类结果：{result}<br>图片：<img src='{image_url}' alt='上传的图片'>" \
                                f"<br>对应分割图片：<img src='{mask_image_url}' alt='分割图片'>\n"
                else:
                    image_result += f"用户: 上传图片并分类\n医疗助手: 图片分类结果：{result}<br>图片：<img src='{image_url}' alt='上传的图片'>" \
                                   f"<br>未找到分割图片。\n"

                # conversation_history += f"用户: 上传图片并分类\n医疗助手: 图片分类结果：{result}<br>图片：<img src='image_url>' alt='上传的图片'>" \
                #                        f"<br>对应分割图片：<img src='{mask_image_url}' alt='分割图片'>\n" if mask_image_path else \
                #                        f"用户: 上传图片并分类\n医疗助手: 图片分类结果：{result}><br>图片：<img src='image_url>' alt='上传的图片'>" \
                #                        f"<br>未找到对应分割图片。\n"

                error_message = ""
            else:
                error_message = "上传图片失败，请检查文件是否有效或重试。"
        elif 'user_message' in request.form:
            user_message = request.form['user_message']

            if not user_message.strip():
                error_message = "请输入有效的问题内容。"
            else:
                    try:
                        zhipuai_response = get_zhipuai_response(user_message)
                        conversation_history += f"用户: {user_message}\n医疗助手: {zhipuai_response}\n"
                    except Exception as e:
                        error_message = f"智谱AI服务请求失败: {e}"

    return render_template('index.html', conversation_history=conversation_history, image_result=image_result, error_message=error_message)

def find_mask_image(folder_path, original_filename):
    """
    在指定的文件夹路径下，根据原始文件名查找对应的掩码图片。

    参数：
    - folder_path：要查找掩码图片的文件夹路径。
    - original_filename：原始图像的文件名。

    返回值：
    - 如果找到对应的掩码图片，则返回该掩码图片在static文件夹下的新路径（经过复制操作后的路径）；否则返回None。
    """
    name, ext = os.path.splitext(original_filename)
    mask_filename = name + '_mask' + ext
    for root, dirs, files in os.walk(folder_path):
        if mask_filename in files:
            mask_image_path = os.path.join(root, mask_filename)

            # 创建保存掩码图片的文件夹（如果不存在）
            os.makedirs(MASK_IMAGE_UPLOAD_DIR, exist_ok=True)

            # 生成保存到static文件夹下的新路径
            new_mask_image_path = os.path.join(MASK_IMAGE_UPLOAD_DIR, mask_filename)

            # 复制文件到static文件夹下
            shutil.copy(mask_image_path, new_mask_image_path)

            return new_mask_image_path
    return None

@app.route('/clear_history', methods=['POST'])
def clear_history():
    global conversation_history
    global image_result

    conversation_history = ""
    image_result = ""

    return jsonify({"success": True})

if __name__ == '__main__':
    app.run(debug=True)