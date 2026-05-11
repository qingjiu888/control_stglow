from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUT_PATH = r"D:\code\linux\STGlow-UAV\轨迹预测算法创新方向周报.docx"


def set_east_asia_font(run, font_name="Microsoft YaHei"):
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def set_spacing(paragraph, before=0, after=6, line=1.15):
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = line


def shade_paragraph(paragraph, fill):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = p_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        p_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def add_title(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_spacing(p, before=8, after=6)
    r = p.add_run("周报：轨迹预测算法创新方向")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(31, 78, 121)
    set_east_asia_font(r)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_spacing(p, after=12)
    r = p.add_run("基于运动意图、动力学一致性与语义八叉树先验的 STGlow 改进")
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(89, 89, 89)
    set_east_asia_font(r)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    set_spacing(p, before=10 if level == 1 else 5, after=4)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(15 if level == 1 else 12.5)
    r.font.color.rgb = RGBColor(31, 78, 121) if level == 1 else RGBColor(63, 63, 63)
    set_east_asia_font(r)


def add_body(doc, text, after=6):
    p = doc.add_paragraph()
    set_spacing(p, after=after)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    set_east_asia_font(r)


def add_bullet(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.2)
    set_spacing(p, after=4)
    r = p.add_run("• ")
    r.font.size = Pt(10.5)
    set_east_asia_font(r)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    set_east_asia_font(r)


def add_label_line(doc, label, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.25)
    set_spacing(p, after=4)
    r = p.add_run(label + "：")
    r.bold = True
    r.font.size = Pt(10.5)
    set_east_asia_font(r)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    set_east_asia_font(r)


def add_callout(doc, title, body, fill="EAF2F8"):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.15)
    p.paragraph_format.right_indent = Cm(0.15)
    set_spacing(p, before=5, after=2)
    shade_paragraph(p, fill)
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(31, 78, 121)
    set_east_asia_font(r)

    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.15)
    p.paragraph_format.right_indent = Cm(0.15)
    set_spacing(p, after=8)
    shade_paragraph(p, fill)
    r = p.add_run(body)
    r.font.size = Pt(10.5)
    set_east_asia_font(r)


def build_doc():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    styles = doc.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    styles["Normal"].font.size = Pt(10.5)

    add_title(doc)
    add_label_line(doc, "汇报人", "待填写")
    add_label_line(doc, "汇报日期", "2026 年 4 月 27 日")
    add_label_line(doc, "研究对象", "动态目标轨迹预测算法，基础模型为 STGlow。")
    add_label_line(doc, "应用背景", "ORB-SLAM3 构建语义八叉树地图后，提取动态目标历史轨迹并输入轨迹预测模型。本文档只讨论轨迹预测算法本身的创新，不讨论预测结果如何融合回地图。")

    add_callout(
        doc,
        "本周调整",
        "上一版内容偏向“建图与预测融合”。本版将创新点收束到轨迹预测模型内部：不是简单增加一个地图编码接口，而是在 STGlow 的潜变量采样、解码方式和损失函数中引入运动意图、动力学一致性和语义八叉树场景先验，使预测轨迹更符合动态目标运动规律和当前场景约束。",
    )

    add_heading(doc, "一、为什么不直接做普通地图编码", 1)
    add_body(
        doc,
        "如果只是把实时语义八叉树地图编码成一个特征向量，再拼接到 STGlow 输入中，容易被认为是模块堆叠。老师追问“是否真的有用”时，如果当前预测结果并不明显出现穿墙或禁区穿越，仅凭地图编码很难证明必要性。"
    )
    add_body(
        doc,
        "因此，轨迹预测算法的创新不能只停留在“增加地图输入”。更合理的做法是：先分析 STGlow 在动态目标预测中的真实不足，再让语义地图、运动状态和动力学约束分别解决这些不足。"
    )
    add_bullet(doc, "不足一：STGlow 生成多条未来坐标，但每条轨迹不一定满足速度、加速度和转弯连续性。")
    add_bullet(doc, "不足二：模型对不同运动意图使用同一套隐变量分布，急转弯、减速、悬停等机动状态容易被平均化。")
    add_bullet(doc, "不足三：多模态采样时只追求 ADE/FDE 最优，其他采样分支可能运动不合理或与场景语义冲突。")

    add_heading(doc, "二、拟定算法创新主线", 1)
    add_callout(
        doc,
        "拟定题目",
        "基于运动意图条件化与动力学一致约束的语义先验 STGlow 轨迹预测方法。",
        fill="E2F0D9",
    )
    add_body(
        doc,
        "该方向仍然以轨迹预测算法为核心。语义八叉树地图只作为预测模型中的场景先验，用于约束潜变量采样、轨迹重加权和损失设计；最终目标是提升动态目标未来轨迹的精度、合理性和多模态有效性。"
    )

    add_heading(doc, "三、创新点 1：运动意图条件化潜变量预测", 1)
    add_body(
        doc,
        "当前 STGlow 的潜变量采样近似使用统一高斯分布，不区分目标当前运动状态。对于动态目标，直行、转弯、加速、减速、悬停等状态对应的未来轨迹分布差异很大。若统一建模，容易导致预测分布被平均化。"
    )
    add_body(
        doc,
        "计划从历史轨迹中自动估计运动意图标签或软概率，并将其作为条件输入到 STGlow 的 flow coupling 和 goal decoder 中，使模型根据当前运动状态生成不同的未来分布。"
    )
    add_bullet(doc, "输入特征：位置、速度、加速度、航向角变化率、速度变化率。")
    add_bullet(doc, "意图类别：直行、左/右转、加速、减速、低速/悬停。")
    add_bullet(doc, "模型改动：增加运动意图编码器，输出意图 embedding，参与 history encoding、latent prior 和 decoder 初始化。")
    add_bullet(doc, "预期作用：提高急转弯、加减速等非匀速场景的预测精度，减少多模态轨迹被平均化的问题。")

    add_heading(doc, "四、创新点 2：动力学一致解码器", 1)
    add_body(
        doc,
        "现有 STGlow 解码器直接输出未来相对坐标点，容易产生轨迹抖动、速度突变或不符合目标运动规律的预测。针对动态目标轨迹预测，计划将解码方式从“直接输出坐标”改为“输出控制量并积分成轨迹”。"
    )
    add_body(
        doc,
        "具体来说，decoder 每一步输出速度增量或加速度，再根据上一时刻位置和速度递推得到未来位置。这样预测轨迹天然具备时间连续性，也更符合真实运动过程。"
    )
    add_bullet(doc, "原始方式：decoder 直接输出未来位置序列。")
    add_bullet(doc, "改进方式：decoder 输出加速度或速度增量，通过运动学积分得到位置。")
    add_bullet(doc, "新增损失：速度平滑损失、加速度约束损失、jerk 平滑损失、最大速度/加速度违规损失。")
    add_bullet(doc, "关键点：这些动力学损失应作用于所有 K 条采样轨迹，而不只作用于 best-of-many 中最接近真值的一条。")

    add_heading(doc, "五、创新点 3：语义八叉树引导的轨迹一致性约束", 1)
    add_body(
        doc,
        "语义八叉树不再作为简单拼接输入，而是用于构建可解释的场景一致性约束。模型生成 K 条轨迹后，查询局部语义八叉树，判断轨迹分支是否进入静态障碍区域、是否穿过不可通行语义区域、是否偏离可运动区域。"
    )
    add_body(
        doc,
        "该约束可以用于训练阶段的损失，也可以用于推理阶段的轨迹重加权。这样地图的作用不是“堆一个编码器”，而是明确回答：预测分支是否与当前场景语义一致。"
    )
    add_bullet(doc, "训练阶段：对与语义八叉树冲突的轨迹加入 map consistency loss。")
    add_bullet(doc, "推理阶段：对 K 条预测轨迹计算一致性得分，并重加权多模态分支。")
    add_bullet(doc, "与普通地图编码的区别：不依赖网络自己学习地图是否有用，而是将场景约束显式作用到轨迹分布。")
    add_bullet(doc, "预期作用：降低不符合场景结构的预测分支，提高多模态轨迹的有效比例。")

    add_heading(doc, "六、整体算法流程", 1)
    add_bullet(doc, "从动态目标历史轨迹中计算速度、加速度和航向变化，得到运动状态特征。")
    add_bullet(doc, "运动意图编码器输出意图 embedding，并作为条件输入 STGlow。")
    add_bullet(doc, "STGlow 根据历史轨迹和运动意图生成 K 条未来潜变量分支。")
    add_bullet(doc, "动力学解码器输出速度增量或加速度，并积分得到未来轨迹。")
    add_bullet(doc, "查询局部语义八叉树，为每条轨迹计算场景一致性得分。")
    add_bullet(doc, "训练时联合优化 ADE/FDE、flow likelihood、动力学一致损失和语义一致损失。")
    add_bullet(doc, "推理时根据模型概率、运动合理性和语义一致性对多模态轨迹进行重排序。")

    add_heading(doc, "七、损失函数设计", 1)
    add_body(
        doc,
        "计划总损失由四部分组成：轨迹预测损失、flow 似然损失、动力学一致损失和语义地图一致损失。"
    )
    add_bullet(doc, "轨迹预测损失：使用 ADE/FDE 或 best-of-many 轨迹误差，保证基础预测精度。")
    add_bullet(doc, "flow 似然损失：保留 STGlow 原本的生成式建模能力。")
    add_bullet(doc, "动力学一致损失：约束速度、加速度和 jerk，使所有采样轨迹都满足基本运动规律。")
    add_bullet(doc, "语义一致损失：惩罚进入静态障碍或语义冲突区域的预测轨迹。")

    add_heading(doc, "八、实验验证方案", 1)
    add_body(
        doc,
        "实验应证明算法创新确实改善轨迹预测，而不仅仅是模块增加。除 ADE/FDE 外，需要加入反映轨迹合理性和多模态有效性的指标。"
    )
    add_bullet(doc, "基础指标：ADE、FDE、minADE、minFDE。")
    add_bullet(doc, "机动场景指标：分别统计直行、转弯、加速、减速、低速/悬停场景下的 ADE/FDE。")
    add_bullet(doc, "动力学指标：速度违规率、加速度违规率、平均 jerk、轨迹平滑度。")
    add_bullet(doc, "语义一致指标：轨迹-地图冲突率、不可通行区域穿越率。")
    add_bullet(doc, "多模态指标：有效轨迹比例、轨迹多样性、重加权前后 top-k 命中率。")

    add_heading(doc, "九、消融实验设计", 1)
    add_bullet(doc, "Baseline：原始 STGlow。")
    add_bullet(doc, "Baseline + 运动意图条件化：验证意图建模是否改善机动场景。")
    add_bullet(doc, "Baseline + 动力学解码：验证控制量积分和动力学损失是否减少不合理轨迹。")
    add_bullet(doc, "Baseline + 语义一致性约束：验证语义八叉树先验是否减少场景冲突轨迹。")
    add_bullet(doc, "完整模型：运动意图条件化 + 动力学一致解码 + 语义一致性约束。")

    add_heading(doc, "十、下一步计划", 1)
    add_bullet(doc, "先在现有 STGlow 代码中定位 decoder、infer 和 loss 计算位置，确定最小改动路径。")
    add_bullet(doc, "实现历史轨迹运动状态特征提取和意图标签自动划分。")
    add_bullet(doc, "将 decoder 的直接坐标输出改为速度增量或加速度输出，并增加积分模块。")
    add_bullet(doc, "增加动力学一致损失，并确保该损失作用于所有 K 条预测分支。")
    add_bullet(doc, "实现语义八叉树查询接口，用于训练损失或推理阶段轨迹重加权。")
    add_bullet(doc, "完成消融实验，重点观察转弯、加减速和低速场景的预测改进。")

    add_heading(doc, "十一、本周总结", 1)
    add_body(
        doc,
        "本周将创新方向从“建图与预测融合”重新聚焦到“轨迹预测算法改进”。拟定的算法创新不是简单增加地图编码，而是在 STGlow 的潜变量条件、解码机制和损失函数中加入运动意图、动力学一致性和语义八叉树场景先验。该方向能够直接回答模型为什么需要改进、改进在哪里，以及如何通过消融实验验证有效性。"
    )

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run("轨迹预测算法创新方向周报")
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(128, 128, 128)
    set_east_asia_font(r)

    doc.save(OUT_PATH)


if __name__ == "__main__":
    build_doc()
