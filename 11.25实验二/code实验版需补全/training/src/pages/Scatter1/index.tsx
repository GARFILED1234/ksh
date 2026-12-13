
import React, { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { useModel } from 'umi';
import './index.less';

const Scatter1: React.FC = () => {
    const { s1Data } = useModel('test');
    const svgRef = useRef<SVGSVGElement>(null);

    const margin = { left: 30, right: 10, top: 10, bottom: 20 };

    const drawScatter = (data: any[]) => {
        const width = svgRef.current?.clientWidth!;
        const height = svgRef.current?.clientHeight!;

        const clipWidth = width - margin.left - margin.right;
        const clipHeight = height - margin.top - margin.bottom;

        const svg = d3.select(svgRef.current).select('.main');

        // 清空之前绘制的内容
        svg.selectAll('*').remove();

        // 统计每个 group 的节点数量
        const groupData = d3.rollups(
            data,
            v => v.length,
            d => d.group
        ).map(([group, count]) => ({
            group,
            count,
        })).sort((a, b) => a.group - b.group);

        // 设置坐标轴比例尺
        const xScale = d3.scaleBand()
            .domain(groupData.map(d => String(d.group)))
            .range([0, clipWidth])
            .padding(0.2);

        const yScale = d3.scaleLinear()
            .domain([0, d3.max(groupData, d => d.count) || 1])
            .nice()
            .range([clipHeight, 0]);

        // 设置坐标轴
        const g = svg.append('g');

        g.append('g')
            .attr('transform', `translate(0, ${clipHeight})`)
            .call(d3.axisBottom(xScale));

        g.append('g')
            .call(d3.axisLeft(yScale));

        // 绘制直方图
        g.selectAll('.bar')
            .data(groupData)
            .enter()
            .append('rect')
            .attr('class', 'bar')
            .attr('x', d => xScale(String(d.group))!)
            .attr('y', d => yScale(d.count))
            .attr('width', xScale.bandwidth())
            .attr('height', d => clipHeight - yScale(d.count))
            .attr('fill', '#69b3a2');

    };

    useEffect(() => {
        drawScatter(s1Data);
    }, [s1Data]);

    return (
        <svg
            ref={svgRef}
            style={{
                width: '50vw',
                height: '100vh',
            }}
        >
            <g
                className="force"
                transform={`translate(${margin.left + 200}, ${margin.top + 300})`}
            ></g>

            <g
                className="main"
                transform={`translate(${margin.left}, ${margin.top})`}
            ></g>
        </svg>
    );
};

export default Scatter1;
