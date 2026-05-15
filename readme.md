[基于pytorch的医学大模型诊断咨询系统](https://gitee.com/he-kai0524/medicine-based-on-pytorch)

基于pytorch框架开发超声图像分割模型，获取分割之后图像的形状特诊，转换为文字表达；开发分类模型区分图像的病情；部署大模型，根据分割和分类结果，咨询病情的严重程度，并给出治疗建议。

segmentation.py文件为分隔模型代码

train.py为模型训练代码

app.py为主运行文件

所需的环境通过pip install -r requirements.txt即可下载